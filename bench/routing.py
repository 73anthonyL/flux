"""Ways of spreading requests over several GPUs, on traffic with prefixes that were really shared.

The requests are those of Kimi's servers (Mooncake traces, Apache 2.0, arXiv 2407.00079). They say
when each arrived, how long it was, and which blocks of 512 prompt tokens were the same as earlier
ones. The prompts average 9,000 to 12,000 tokens, which is too much for a T4, so all prompts and
blocks are shrunk to an eighth. The tokens are random. Answers keep their length.

The recorded times are 3 seconds apart, with up to 47 requests at each. That looks like rounding, so
each group is spread at random over its 3 seconds, in the recorded order.

    python bench/routing.py simulate --out results/routing_simulated.json
    python bench/routing.py serve --model DIR --out results/t4_routing.json

`simulate` predicts with step times fitted on a T4. `serve` starts a flux server on each GPU and
sends the requests through the router over HTTP. `routing.py` was developed with the conversation
trace. The tool-agent trace is for checking.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity import TARGET, step_models

from flux.cluster import simulate
from flux.engine import Engine, Run
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.routing import Router, Routing
from flux.scheduler import Request, SchedulerConfig

SOURCE = (
    "https://raw.githubusercontent.com/kvcache-ai/Mooncake/"
    "3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/{}_trace.jsonl"
)
TRACES = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}
SMALLER = 8
ROUNDED_TO = 3000  # milliseconds
BLOCK = 16
VOCAB = 150_000
SHOWN = ["met_target_fraction", "ttft_p50", "ttft_p95", "gap_p99", "cached_prompt_fraction"]


def recorded(name: str) -> list[dict]:
    path = Path.home() / f".cache/flux/mooncake/{name}_trace.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE.format(name), timeout=60) as reply:
            path.write_bytes(reply.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACES[name]:
        raise ValueError(f"{path} is not the trace that the results came from")
    return [json.loads(line) for line in data.splitlines()]


def arrival_times(recorded_ms: list[int], rate: float) -> list[float]:
    """Seconds from the first request, with all gaps stretched alike to reach the rate. The same
    recorded times always give the same result."""
    within = np.random.default_rng(0).uniform(0, ROUNDED_TO, len(recorded_ms))
    # Sorting changes nothing but the order within a group, because groups do not overlap.
    times = np.sort(np.round(np.array(recorded_ms) / ROUNDED_TO) * ROUNDED_TO + within)
    times -= times[0]
    return (times * (len(times) - 1) / times[-1] / rate).tolist()


def replay(name: str, count: int, rate: float, seed: int = 0) -> list[Request]:
    """The first requests of a trace. Another seed gives other tokens, so that nothing is still
    cached from the last run."""
    rows, blocks = recorded(name)[:count], {}

    def tokens(block: int) -> list[int]:
        if block not in blocks:
            rng = np.random.default_rng([seed, block])
            blocks[block] = rng.integers(VOCAB, size=512 // SMALLER).tolist()
        return blocks[block]

    times = arrival_times([row["timestamp"] for row in rows], rate)
    requests = []
    for i, row in enumerate(rows):
        prompt = [token for block in row["hash_ids"] for token in tokens(block)]
        prompt = prompt[: max(1, row["input_length"] // SMALLER)]
        requests.append(Request(i, prompt, row["output_length"], arrival=times[i]))
    return requests


def simulated(job: tuple) -> dict:
    model, name, count, workers, routing, rate, cache_tokens = job
    engines = [
        Engine(SimExecutor(model), KVCache(cache_tokens // BLOCK, BLOCK), SchedulerConfig())
        for _ in range(workers)
    ]
    router = Router(workers, routing, cache_tokens=cache_tokens)
    runs = simulate(engines, router, replay(name, count, rate * workers))
    together = Run([request for run in runs for request in run.requests])
    return {
        "trace": name,
        "workers": workers,
        "routing": str(routing),
        "rate_per_worker": rate,
        "requests_per_worker": [len(run.requests) for run in runs],
        **summarize(together, TARGET),
    }


def show(row: dict) -> None:
    numbers = "".join(f"{row[k]:9.2f}" for k in SHOWN)
    head = f"{row['trace']:13}{row['workers']} x {row['rate_per_worker']:<5g}{row['routing']:16}"
    print(head + numbers, flush=True)


def run_simulations(args: argparse.Namespace) -> dict:
    model = step_models(args.hardware)["roofline"]
    jobs = [
        (model, name, args.requests, workers, routing, rate, args.cache_tokens)
        for name in args.traces
        for workers in args.workers
        for rate in args.rates
        for routing in args.routings
    ]
    rows = []
    with ProcessPoolExecutor(args.processes) as pool:
        for row in pool.map(simulated, jobs):
            rows.append(row)
            show(row)
    return {"simulated": True, "hardware": str(args.hardware), "rows": rows}


def ask(address: str, request: Request, began: float, failures: list[str]) -> None:
    """Send one request, and note when each piece of the answer arrives."""
    host, port = address.split(":")
    body = {
        "prompt": request.prompt,
        "max_tokens": request.max_new_tokens,
        "stream": True,
        "ignore_eos": True,
    }
    connection = http.client.HTTPConnection(host, int(port), timeout=600)
    try:
        connection.request("POST", "/v1/completions", json.dumps(body))
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"status {response.status}: {response.read(200)!r}")
        last = b""
        for line in response:
            if line.startswith(b"data: {"):
                request.token_times.append(time.perf_counter() - began)
            last = line if line.strip() else last
        if b"[DONE]" not in last:
            raise RuntimeError("the answer broke off")
        request.finished_at = request.token_times[-1]
    except (OSError, RuntimeError, http.client.HTTPException) as error:
        failures.append(repr(error))
    finally:
        connection.close()


def wait_until_up(address: str, process: subprocess.Popen) -> None:
    host, port = address.split(":")
    for _ in range(600):
        if process.poll() is not None:
            raise RuntimeError(f"{address} stopped")
        try:
            connection = http.client.HTTPConnection(host, int(port), timeout=2)
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"{address} did not start")


def run_servers(args: argparse.Namespace) -> dict:
    import torch
    from common import environment

    count = args.workers[0]
    addresses = [f"127.0.0.1:{8001 + i}" for i in range(count)]
    processes = []
    rows, seed = [], 0
    try:
        for i, address in enumerate(addresses):
            command = [sys.executable, "-m", "flux.server", "--model", str(args.model)]
            command += ["--port", address.split(":")[1], "--kv-gb", str(args.kv_gb)]
            gpu = os.environ | {"CUDA_VISIBLE_DEVICES": str(i)}
            processes.append(subprocess.Popen(command, env=gpu))
        for address, process in zip(addresses, processes, strict=True):
            wait_until_up(address, process)

        def serve(name: str, requests: int, rate: float, routing: Routing, seed: int) -> dict:
            command = [sys.executable, "-m", "flux.router", "--workers", *addresses]
            command += ["--port", "8000", "--routing", str(routing)]
            command += ["--cache-tokens", str(args.cache_tokens)]
            router = subprocess.Popen(command)
            try:
                wait_until_up("127.0.0.1:8000", router)
                plan, failures, threads = replay(name, requests, rate * count, seed), [], []
                began = time.perf_counter()
                for request in plan:
                    time.sleep(max(0.0, began + request.arrival - time.perf_counter()))
                    thread = threading.Thread(
                        target=ask, args=("127.0.0.1:8000", request, began, failures)
                    )
                    thread.start()
                    threads.append(thread)
                for thread in threads:
                    thread.join()
            finally:
                router.terminate()
                router.wait()
            if failures:
                raise RuntimeError(f"{len(failures)} requests failed, such as {failures[0]}")
            first = [r.token_times[0] - r.arrival for r in plan]
            pauses = np.concatenate([np.diff(r.token_times) for r in plan])
            return {
                "trace": name,
                "workers": count,
                "routing": str(routing),
                "rate_per_worker": rate,
                "requests": requests,
                "met_target_fraction": float(np.mean([TARGET.met_by(r) for r in plan])),
                "ttft_p50": float(np.percentile(first, 50)),
                "ttft_p95": float(np.percentile(first, 95)),
                "gap_p50": float(np.percentile(pauses, 50)),
                "gap_p99": float(np.percentile(pauses, 99)),
                "ttft": first,
            }

        serve(args.traces[0], min(40, args.requests), 1.0, Routing.FEWEST, seed=10_000)  # warm-up
        for name in args.traces:
            for rate in args.rates:
                for turn in range(args.rounds):
                    for routing in args.routings[:: 1 if turn % 2 == 0 else -1]:
                        seed += 1  # the same requests with new tokens
                        row = serve(name, args.requests, rate, routing, seed)
                        rows.append(row)
                        show(row | {"cached_prompt_fraction": float("nan")})
    finally:
        for process in processes:
            process.terminate()
    result = {"environment": environment(args.device), "gpus": torch.cuda.device_count()}
    return result | {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["simulate", "serve"])
    parser.add_argument("--hardware", type=Path, default=Path("results/t4_run2/hardware.json"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--traces", nargs="+", choices=[*TRACES], default=["toolagent"])
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--rates", type=float, nargs="+", default=[1, 1.5, 2, 2.5, 3])
    parser.add_argument(
        "--routings", type=Routing, nargs="+", choices=[*Routing], default=[*Routing]
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--kv-gb", type=float, default=7.5)
    parser.add_argument("--cache-tokens", type=int, default=262_144)
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_simulations(args) if args.what == "simulate" else run_servers(args)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
