"""What clients get when twice as many ask as a server can serve, with and without a limit.

    python bench/overload.py --model DIR --device mps --out results/m1_overload.json

Requests arrive at random times at a rate that the server cannot keep up with, through the router.
Without a limit all are taken, and each waits behind everyone before it. With one, the router
answers some with status 429 at once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from common import environment


async def ask(port: int, prompt: list[int], tokens: int, seed: int) -> dict:
    """When the first event came and whether the answer was complete, or the refusal."""
    began = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    body = {"prompt": prompt, "max_tokens": tokens, "ignore_eos": True, "stream": True}
    raw = json.dumps(body | {"seed": seed}).encode()
    writer.write(
        b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(raw)
    )
    writer.write(raw)
    status = int((await reader.readline()).split()[1])
    first = None
    async for line in reader:
        if first is None and line.startswith(b"data: "):
            first = time.monotonic() - began
    writer.close()
    return {"status": status, "first_s": first, "end_s": time.monotonic() - began}


async def load(port: int, rate: float, seconds: float, args: argparse.Namespace) -> list[dict]:
    rng = random.Random(args.seed)
    tasks, due, i = [], time.monotonic(), 0
    end = due + seconds
    while (due := due + rng.expovariate(rate)) < end:
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        prompt = [rng.randrange(1000, 50_000) for _ in range(args.prompt)]
        tasks.append(asyncio.create_task(ask(port, prompt, args.tokens, i)))
        i += 1
    return await asyncio.gather(*tasks)


def wait_for(port: int, up: str) -> None:
    for _ in range(600):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as reply:
                if up in reply.read().decode():
                    return
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("it did not start")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kv-gb", default="0.5")
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--most-each", type=int, default=16)
    parser.add_argument("--times", type=float, default=2.0, help="the capacity")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--target", type=float, default=2.0, help="seconds to the first token")
    parser.add_argument("--port", type=int, default=9300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    server, routers = args.port, {"no limit": args.port + 1, "limit": args.port + 2}
    python = [sys.executable, "-m"]
    options = ["--device", args.device, "--kv-gb", args.kv_gb, "--max-running", str(args.most_each)]
    processes = [
        subprocess.Popen(
            [*python, "flux.server", "--model", args.model, *options, "--port", str(server)]
        )
    ]
    rows = []
    try:
        wait_for(server, "ok")
        for name, port in routers.items():
            limit = ["--most-each", str(args.most_each)] if name == "limit" else []
            command = [*python, "flux.router", "--workers", f"127.0.0.1:{server}", *limit]
            processes.append(subprocess.Popen([*command, "--port", str(port)]))
            wait_for(port, '"up": true')
        # The capacity is how fast a crowd is served that arrives all at once.
        began, count = time.monotonic(), 4 * args.most_each

        async def crowd() -> None:
            prompts = [[1000 + i] * args.prompt for i in range(count)]
            await asyncio.gather(*(ask(routers["no limit"], p, args.tokens, 0) for p in prompts))

        asyncio.run(crowd())
        capacity = count / (time.monotonic() - began)
        for name, port in routers.items():
            answers = asyncio.run(load(port, args.times * capacity, args.seconds, args))
            served = [a for a in answers if a["status"] == 200]
            firsts = [a["first_s"] for a in served]
            refused = [a["end_s"] for a in answers if a["status"] == 429]
            rows.append(
                {
                    "router": name,
                    "requests": len(answers),
                    "served": len(served),
                    "turned_away": len(refused),
                    "other_failures": len(answers) - len(served) - len(refused),
                    "first_token_s": dict(
                        zip(("p50", "p95"), np.percentile(firsts, (50, 95)).tolist(), strict=True)
                    ),
                    "served_in_time": sum(first <= args.target for first in firsts),
                    "refused_after_ms_p95": 1e3 * np.percentile(refused, 95) if refused else None,
                }
            )
            print(rows[-1], flush=True)
    finally:
        for process in processes:
            process.kill()
            process.wait()
    options = {name: str(value) for name, value in vars(args).items() if name != "model"}
    result = {"environment": environment(args.device), "model": args.model.name}
    result |= {"options": options, "capacity_per_s": capacity, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
