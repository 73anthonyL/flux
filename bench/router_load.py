"""How many streams one router carries, and how much later each token arrives because of it.

    python bench/router_load.py --streams 100 400 1600 --out results/m1_router_load.json

The workers here are stand-ins that only send events at a steady pace, so that the router is what
is measured and not a model. Every event carries the time at which it was sent. All processes run
on one machine and share its clock. `direct` is the same without a router.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

EVENT = {
    "id": "flux-1234",
    "object": "chat.completion.chunk",
    "created": 1_800_000_000,
    "model": "Qwen2.5-1.5B-Instruct",
    "choices": [{"index": 0, "finish_reason": None, "delta": {"content": " token"}}],
}


async def read_request(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    head = await reader.readuntil(b"\r\n\r\n")
    length = next(
        (
            int(x.split(b":")[1])
            for x in head.split(b"\r\n")
            if x.lower().startswith(b"content-len")
        ),
        0,
    )
    return head, await reader.readexactly(length)


async def stand_in(port: int) -> None:
    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head, raw = await read_request(reader)
            if head.startswith(b"GET"):
                body = b'{"status": "ok"}'
                writer.write(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
                return
            body = json.loads(raw)
            writer.write(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            due = time.monotonic()
            for i in range(body["max_tokens"]):
                due += body["gap"]
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                event = json.dumps(EVENT | {"sent": time.monotonic()})
                writer.write(f": [{i}]\ndata: {event}\n\n".encode())
                await writer.drain()
            writer.write(b"data: [DONE]\n\n")
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", port, backlog=4096)
    await server.serve_forever()


async def ask(port: int, number: int, tokens: int, gap: float) -> tuple[float, list[float]]:
    """The seconds until the answer began, less one gap, and how late each event was."""
    began = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        content = f"{number} " + "Tell me something about the weather in Vancouver. " * 20
        body = {"messages": [{"role": "user", "content": content}], "stream": True}
        raw = json.dumps(body | {"max_tokens": tokens, "gap": gap}).encode()
        head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
        writer.write(head + b"Content-Type: application/json\r\nContent-Length: ")
        writer.write(b"%d\r\n\r\n%s" % (len(raw), raw))
        first, late, done = 0.0, [], False
        async for line in reader:
            if line.startswith(b"data: {"):
                now = time.monotonic()
                first = first or now - began - gap
                late.append(now - json.loads(line[6:])["sent"])
            done = done or line.startswith(b"data: [DONE]")
        if not done or len(late) != tokens:
            raise ConnectionError(f"{len(late) > 0 and 'broken off' or 'no answer'}")
        return first, late
    finally:
        writer.close()


async def clients(port: int, streams: int, seconds: float, tokens: int, gap: float) -> tuple:
    """So many at a time, each asking again when it has its answer."""
    firsts, late, failed, end = [], [], Counter(), time.monotonic() + seconds

    async def one(i: int) -> None:
        await asyncio.sleep(i / streams * tokens * gap)  # not all at once
        while time.monotonic() < end:
            try:
                first, delays = await ask(port, i, tokens, gap)
                firsts.append(first)
                late.extend(delays)
            except (OSError, asyncio.IncompleteReadError) as error:
                failed[f"{type(error).__name__}: {error}"[:80]] += 1
                await asyncio.sleep(0.1)

    await asyncio.gather(*(one(i) for i in range(streams)))
    return firsts, late, failed


def run_clients(args: tuple) -> tuple:
    return asyncio.run(clients(*args))


def middle_and_tail(milliseconds: np.ndarray) -> dict[str, float]:
    p50, p99 = np.percentile(milliseconds, (50, 99)).tolist()
    return {"p50": p50, "p99": p99}


def cpu_seconds(pid: int) -> float:
    """Of a process so far, from `ps`."""
    text = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True)
    parts = text.stdout.strip().replace("-", ":").split(":")
    return sum(float(x) * 60**i for i, x in enumerate(reversed(parts)))


def main() -> None:
    if sys.argv[1:2] == ["stand-in"]:
        return asyncio.run(stand_in(int(sys.argv[2])))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, nargs="+", default=[100, 400, 1600])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--client-processes", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--gap", type=float, default=0.03, help="seconds between two tokens")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ports = [args.port + 1 + i for i in range(args.workers)]
    processes = [subprocess.Popen([sys.executable, __file__, "stand-in", str(p)]) for p in ports]
    time.sleep(1)
    command = [sys.executable, "-m", "flux.router", "--port", str(args.port), "--workers"]
    router = subprocess.Popen([*command, *(f"127.0.0.1:{p}" for p in ports)])
    processes.append(router)
    time.sleep(2)
    rows = []
    try:
        with multiprocessing.get_context("spawn").Pool(args.client_processes) as pool:
            for streams in args.streams:
                for way in ("direct", "router"):
                    share = streams // args.client_processes
                    targets = [args.port if way == "router" else p for p in ports]
                    work = [
                        (targets[i % len(targets)], share, args.seconds, args.tokens, args.gap)
                        for i in range(args.client_processes)
                    ]
                    used, began = cpu_seconds(router.pid), time.monotonic()
                    parts = pool.map(run_clients, work)
                    took = time.monotonic() - began
                    firsts = np.concatenate([p[0] for p in parts]) * 1e3
                    late = np.concatenate([p[1] for p in parts]) * 1e3
                    row = {
                        "streams": streams,
                        "way": way,
                        "answers": len(firsts),
                        "failed": sum((p[2] for p in parts), Counter()),
                        "events_per_s": len(late) / took,
                        "first_event_ms": dict(
                            zip(("p50", "p99"), np.percentile(firsts, (50, 99)), strict=False)
                        ),
                        "event_ms": dict(
                            zip(("p50", "p99"), np.percentile(late, (50, 99)), strict=False)
                        ),
                        "router_cores": (cpu := cpu_seconds(router.pid) - used) / took,
                        "router_us_per_event": 1e6 * cpu / len(late),
                    }
                    rows.append(row)
                    print(json.dumps(row))
    finally:
        for process in processes:
            process.kill()
            process.wait()
    from common import environment

    result = {"environment": environment("cpu"), "cores": os.cpu_count()}
    result |= {"options": vars(args) | {"out": str(args.out)}, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
