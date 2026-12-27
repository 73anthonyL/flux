"""Real processes: three servers and the router, with one server killed while it is busy."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
from test_model import TINY, hf_model  # noqa: E402
from test_server import VOCAB, byte_tokenizer  # noqa: E402

SOURCE = str(Path(__file__).parent.parent / "src")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def start(module: str, port: int, *options: str) -> subprocess.Popen:
    command = [sys.executable, "-m", module, "--port", str(port), *options]
    path = os.pathsep.join([SOURCE, os.environ.get("PYTHONPATH", "")])
    return subprocess.Popen(command, env=os.environ | {"PYTHONPATH": path})


def ask(port: int, path: str, body: dict | None = None) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("POST" if body else "GET", path, json.dumps(body) if body else None)
        response = connection.getresponse()
        return response.status, response.read().decode()
    finally:
        connection.close()


def text_of(reply: str) -> str:
    """The text of an answer, whole or streamed."""
    if not reply.startswith("data: "):
        return json.loads(reply)["choices"][0]["text"]
    events = [line.removeprefix("data: ") for line in reply.split("\n\n") if line]
    return "".join(json.loads(event)["choices"][0]["text"] for event in events[:-1])


def workers_of(router: int) -> list[dict]:
    try:
        return json.loads(ask(router, "/health")[1])["workers"]
    except OSError:
        return []  # it is still starting


def wait_for(condition, seconds: float = 60) -> None:
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline
        time.sleep(0.05)


def test_no_answer_is_lost_when_a_busy_server_is_killed(tmp_path):
    hf_model(replace(TINY, vocab_size=VOCAB)).save_pretrained(tmp_path)
    byte_tokenizer().save(str(tmp_path / "tokenizer.json"))
    ports, router = [free_port() for _ in range(3)], free_port()
    options = ["--model", str(tmp_path), "--device", "cpu", "--kv-gb", "0.01"]
    processes = {port: start("flux.server", port, *options) for port in ports}
    try:
        addresses = [f"127.0.0.1:{port}" for port in ports]
        processes[router] = start("flux.router", router, "--workers", *addresses)
        wait_for(lambda: [w["up"] for w in workers_of(router)] == [True] * 3)

        def body(i: int) -> dict:
            prompt = [i % 7] * 70 + [i]
            settings = {"max_tokens": 80, "seed": i, "temperature": 0.8, "ignore_eos": True}
            return {"prompt": prompt, "stream": i % 2 == 0, **settings}

        with ThreadPoolExecutor(12) as pool:
            jobs = {pool.submit(ask, router, "/v1/completions", body(i)): i for i in range(90)}
            next(as_completed(jobs))
            wait_for(lambda: workers_of(router)[1]["unfinished"] >= 2)
            processes[ports[1]].send_signal(signal.SIGKILL)
            replies = {i: job.result() for job, i in jobs.items()}

        assert [status for status, _ in replies.values()] == [200] * 90
        assert [w["up"] for w in workers_of(router)] == [True, False, True]
        failures = f'flux_router_failures_total{{worker="{addresses[1]}"}} '
        metrics = ask(router, "/metrics")[1]
        assert int(metrics.split(failures)[1].split("\n")[0]) >= 2  # these were answered twice
        assert all(reply.endswith("[DONE]\n\n") for i, (_, reply) in replies.items() if i % 2 == 0)
        for i in range(90):  # as if nothing had happened
            alone = json.loads(ask(ports[0], "/v1/completions", body(i) | {"stream": False})[1])
            assert text_of(replies[i][1]) == alone["choices"][0]["text"]

        processes[ports[1]].wait()
        processes[ports[1]] = start("flux.server", ports[1], *options)
        wait_for(lambda: workers_of(router)[1]["up"])
    finally:
        for process in processes.values():
            process.kill()
            process.wait()
