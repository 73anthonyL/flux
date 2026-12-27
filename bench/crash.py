"""How many half-sent answers survive when their server is killed?

    PYTHONPATH=src python bench/crash.py --model DIR --out results/m1_crash.json

Two servers and the router run on this machine. Clients stream answers of 120 tokens. Once every
answer of the first server is half done, the server gets a SIGKILL. An answer survived if the client
sees its end. PYTHONPATH chooses the version of flux, so an older one can be measured as well.
"""

from __future__ import annotations

import argparse
import http.client
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERVERS, ROUTER = (8131, 8132), 8130
TOKENS = 120
TOPICS = [
    "tides",
    "rust",
    "bread",
    "jazz",
    "volcanoes",
    "chess",
    "glaciers",
    "bees",
    "opera",
    "steam",
    "engines",
    "maps",
    "silk",
    "salt",
    "clocks",
    "bridges",
    "owls",
    "paper",
    "coral",
    "trains",
    "tea",
    "comets",
    "mirrors",
    "kites",
]


def start(module: str, port: int, *options: str) -> subprocess.Popen:
    command = [sys.executable, "-m", module, "--port", str(port), *options]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_until_up(port: int, process: subprocess.Popen) -> None:
    for _ in range(300):
        if process.poll() is not None:
            raise RuntimeError(f"the process for port {port} ended")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.3)
        finally:
            connection.close()
    raise RuntimeError(f"nothing answers on port {port}")


def crash(model: Path, kv_gb: float, temperature: float, seed: int) -> dict:
    received = [0] * len(TOPICS)
    server_of: list[str | None] = [None] * len(TOPICS)
    victim = f"127.0.0.1:{SERVERS[0]}"

    def ask(i: int) -> bool:
        connection = http.client.HTTPConnection("127.0.0.1", ROUTER, timeout=300)
        question = f"Write a long story about {TOPICS[i]}."
        body = {
            "messages": [{"role": "user", "content": question}],
            "max_tokens": TOKENS,
            "temperature": temperature,
            "seed": seed + i,
            "stream": True,
            "ignore_eos": True,
        }
        connection.request("POST", "/v1/chat/completions", json.dumps(body))
        response, last = connection.getresponse(), b""
        server_of[i] = response.headers["X-Flux-Worker"]
        for line in response:
            if line.startswith(b"data: "):
                received[i] += 1
                last = line
        return b"[DONE]" in last

    def half_done() -> bool:
        mine = [n for n, server in zip(received, server_of, strict=True) if server == victim]
        return None not in server_of and min(mine) >= TOKENS // 2

    processes = {}
    try:
        for port in SERVERS:
            options = ("--model", str(model), "--kv-gb", str(kv_gb))
            processes[port] = start("flux.server", port, *options)
        for port in SERVERS:
            wait_until_up(port, processes[port])
        addresses = [f"127.0.0.1:{port}" for port in SERVERS]
        processes[ROUTER] = start("flux.router", ROUTER, "--workers", *addresses)
        wait_until_up(ROUTER, processes[ROUTER])
        with ThreadPoolExecutor(len(TOPICS)) as pool:
            jobs = [pool.submit(ask, i) for i in range(len(TOPICS))]
            while not half_done():
                time.sleep(0.02)
            events = [n for n, server in zip(received, server_of, strict=True) if server == victim]
            processes[SERVERS[0]].send_signal(signal.SIGKILL)
            complete = [job.result() for job in jobs]
    finally:
        for process in processes.values():
            process.kill()
            process.wait()
    hit = [ok for ok, server in zip(complete, server_of, strict=True) if server == victim]
    return {
        "temperature": temperature,
        "events_before_the_crash": events,
        "answers_on_the_killed_server": len(hit),
        "of_these_complete": sum(hit),
        "all_complete": sum(complete),
        "requests": len(TOPICS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kv-gb", type=float, default=0.4)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.8, 0.0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for temperature in args.temperatures:
        for i in range(args.rounds):
            rows.append(crash(args.model, args.kv_gb, temperature, 1000 * i))
            print(rows[-1], flush=True)
    result = {"model": args.model.name, "dtype": "float16", "rows": rows}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
