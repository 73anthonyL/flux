"""Real processes: three servers and the router, with one server killed while it is busy."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
from test_model import TINY, hf_model  # noqa: E402
from test_server import VOCAB, write_snapshot  # noqa: E402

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
    write_snapshot(tmp_path)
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

        # Asked to end instead, a server finishes what it has, and nothing has to be taken over.
        with ThreadPoolExecutor(12) as pool:
            jobs = [pool.submit(ask, router, "/v1/completions", body(i)) for i in range(90)]
            wait_for(lambda: workers_of(router)[0]["unfinished"] >= 2)
            processes[ports[0]].send_signal(signal.SIGTERM)
            assert processes[ports[0]].wait(30) == 0
            again = [job.result() for job in jobs]
        assert [status for status, _ in again] == [200] * 90
        assert [text_of(reply) for _, reply in again] == [text_of(replies[i][1]) for i in range(90)]
        failures = f'flux_router_failures_total{{worker="{addresses[0]}"}} 0'
        assert failures in ask(router, "/metrics")[1]
        # The router itself does the same.
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(ask, router, "/v1/completions", body(i)) for i in range(8)]
            wait_for(lambda: sum(w["unfinished"] for w in workers_of(router)) == 8)
            processes[router].send_signal(signal.SIGTERM)
            last = [text_of(job.result()[1]) for job in jobs]
        assert last == [text_of(reply) for _, reply in again[:8]]
        assert processes[router].wait(30) == 0
    finally:
        for process in processes.values():
            process.kill()
            process.wait()


class SlowWriter(BaseHTTPRequestHandler):
    """Stands for a server that writes an answer for three seconds."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(30):
            self.wfile.write(b"data: %d\n\n" % i)
            self.wfile.flush()
            time.sleep(0.1)
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args: object) -> None:
        pass


def test_open_answers_get_as_much_time_as_the_router_is_told():
    """Kubernetes has to wait longer than that, see deploy/kubernetes."""
    worker = ThreadingHTTPServer(("127.0.0.1", 0), SlowWriter)
    worker.daemon_threads = True
    threading.Thread(target=worker.serve_forever, daemon=True).start()
    address = f"127.0.0.1:{worker.server_port}"
    graces = {free_port(): "0.5", free_port(): "20"}
    routers = {
        port: start("flux.router", port, "--workers", address, f"--grace={grace}")
        for port, grace in graces.items()
    }

    def read(port: int) -> bytes:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        connection.request("POST", "/v1/completions", json.dumps({"prompt": "x", "stream": True}))
        response, got = connection.getresponse(), b""
        try:
            while piece := response.read1():
                got += piece
                if got.count(b"data: ") == 1:
                    routers[port].send_signal(signal.SIGTERM)
        except (OSError, http.client.HTTPException):
            pass
        return got

    try:
        for port in routers:
            wait_for(lambda port=port: workers_of(port))
        with ThreadPoolExecutor(2) as pool:
            hasty, patient = pool.map(read, routers)
        assert b"data: 1\n" in hasty and b"[DONE]" not in hasty
        assert patient.endswith(b"data: [DONE]\n\n")
        assert all(router.wait(10) == 0 for router in routers.values())
    finally:
        for router in routers.values():
            router.kill()
            router.wait()
        worker.shutdown()
