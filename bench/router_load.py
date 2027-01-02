"""How many streams one router carries, and how much later each token arrives because of it.

    python bench/router_load.py --streams 100 400 1600 --out results/m1_router_load.json
    python bench/router_load.py --streams 400 --kills 3 --out results/m1_router_kills.json

The workers here are stand-ins that only send events at a steady pace, so that the router is what
is measured and not a model. Every event carries the time at which it was sent. All processes run
on one machine and share its clock. `direct` is the same without a router, and `kept` is the router
with `--keep`.

With `--kills`, every stream asks for one answer, and the router is killed while they are written.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import multiprocessing
import os
import resource
import signal
import socket
import subprocess
import sys
import time
from argparse import Namespace
from collections import Counter
from multiprocessing.pool import Pool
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
                due += body["gap"] * (i >= len(body.get("answer_so_far", [])))
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                event = json.dumps(EVENT | {"sent": time.monotonic(), "number": i})
                writer.write(f": [{i}]\ndata: {event}\n\n".encode())
                await writer.drain()
            writer.write(b"data: [DONE]\n\n")
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", port, backlog=4096)
    await server.serve_forever()


async def ask(port: int, number: int, tokens: int, gap: float) -> tuple[float, list[float], float]:
    """The seconds until the answer began, less one gap, how late each event was, and the longest
    time without one."""
    began = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        content = f"{number} " + "Tell me something about the weather in Vancouver. " * 20
        body = {"messages": [{"role": "user", "content": content}], "stream": True}
        raw = json.dumps(body | {"max_tokens": tokens, "gap": gap}).encode()
        head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
        writer.write(head + b"Content-Type: application/json\r\nContent-Length: ")
        writer.write(b"%d\r\n\r\n%s" % (len(raw), raw))
        first, late, done, longest, last = 0.0, [], False, 0.0, 0.0
        async for line in reader:
            if line.startswith(b"data: {"):
                now = time.monotonic()
                first = first or now - began - gap
                longest, last = max(longest, now - (last or now)), now
                event = json.loads(line[6:])
                if event["number"] != len(late):
                    raise ConnectionError("a wrong event")
                late.append(now - event["sent"])
            done = done or line.startswith(b"data: [DONE]")
        if not done or len(late) != tokens:
            raise ConnectionError(f"{len(late) > 0 and 'broken off' or 'no answer'}")
        return first, late, longest
    finally:
        writer.close()


async def clients(port: int, streams: int, seconds: float, tokens: int, gap: float) -> tuple:
    """So many at a time, each asking again when it has its answer."""
    firsts, late, failed, end = [], [], Counter(), time.monotonic() + seconds

    async def one(i: int) -> None:
        await asyncio.sleep(i / streams * tokens * gap)  # not all at once
        while time.monotonic() < end:
            try:
                first, delays, _ = await ask(port, i, tokens, gap)
                firsts.append(first)
                late.extend(delays)
            except (OSError, asyncio.IncompleteReadError) as error:
                failed[f"{type(error).__name__}: {error}"[:80]] += 1
                await asyncio.sleep(0.1)

    await asyncio.gather(*(one(i) for i in range(streams)))
    return firsts, late, failed


def run_clients(args: tuple) -> tuple:
    return asyncio.run(clients(*args))


async def once(port: int, streams: int, tokens: int, gap: float) -> tuple[list[float], Counter]:
    """One answer for each stream. Returns the longest pause in each that was whole."""

    async def one(i: int) -> tuple:
        await asyncio.sleep(i / streams)  # macOS cannot take more than 128 in one moment
        return await ask(port, i, tokens, gap)

    answers = await asyncio.gather(*map(one, range(streams)), return_exceptions=True)
    failed = Counter(f"{type(a).__name__}: {a}"[:80] for a in answers if isinstance(a, Exception))
    return [a[2] for a in answers if not isinstance(a, Exception)], failed


def run_once(args: tuple) -> tuple:
    return asyncio.run(once(*args))


def middle_and_tail(milliseconds: np.ndarray) -> dict[str, float]:
    p50, p99 = np.percentile(milliseconds, (50, 99)).tolist()
    return {"p50": p50, "p99": p99}


def cpu_seconds(pid: int) -> float:
    """Of a process so far, from `ps`."""
    text = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True)
    parts = text.stdout.strip().replace("-", ":").split(":")
    return sum(float(x) * 60**i for i, x in enumerate(reversed(parts)))


def parts_of(pid: int) -> list[int]:
    """A process and its children. With `--keep`, the router is the child."""
    found = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
    return [pid, *map(int, found.stdout.split())]


class Router:
    """One router, which somebody starts again whenever it has died."""

    def __init__(self, port: int, workers: list[int], *options: str) -> None:
        self.command = [sys.executable, "-m", "flux.router", "--port", str(port), *options]
        self.command += ["--workers", *(f"127.0.0.1:{p}" for p in workers)]
        self.port, self.kept = port, "--keep" in options
        self.start()

    def start(self) -> None:
        self.process = subprocess.Popen(self.command, stderr=subprocess.DEVNULL)

    def wait(self) -> None:
        for _ in range(1000):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", self.port)).close()
                return
            time.sleep(0.01)
        raise TimeoutError("the router does not start")

    def cpu(self) -> float:
        return sum(map(cpu_seconds, parts_of(self.process.pid)))

    def kill(self) -> None:
        """The process that carries the streams."""
        os.kill(parts_of(self.process.pid)[-1], signal.SIGKILL)
        if not self.kept:
            self.process.wait()
            self.start()

    def stop(self) -> None:
        for pid in reversed(parts_of(self.process.pid)):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        self.process.wait()


def load(pool: Pool, router: Router, targets: list[int], streams: int, args: Namespace) -> dict:
    share = streams // args.client_processes
    work = [
        (targets[i % len(targets)], share, args.seconds, args.tokens, args.gap)
        for i in range(args.client_processes)
    ]
    used, began = router.cpu(), time.monotonic()
    parts = pool.map(run_clients, work)
    took = time.monotonic() - began
    firsts = np.concatenate([p[0] for p in parts]) * 1e3
    late = np.concatenate([p[1] for p in parts]) * 1e3
    cpu = router.cpu() - used
    return {
        "answers": len(firsts),
        "failed": sum((p[2] for p in parts), Counter()),
        "events_per_s": len(late) / took,
        "first_event_ms": middle_and_tail(firsts),
        "event_ms": middle_and_tail(late),
        "router_cores": cpu / took,
        "router_us_per_event": 1e6 * cpu / len(late),
    }


def kills(pool: Pool, router: Router, streams: int, args: Namespace) -> dict:
    share = streams // args.client_processes
    work = [(router.port, share, args.tokens, args.gap)] * args.client_processes
    running = pool.map_async(run_once, work)
    for _ in range(args.kills):
        time.sleep(args.tokens * args.gap / (args.kills + 1))
        router.kill()
    parts = running.get(120)
    pauses = np.concatenate([p[0] for p in parts]) * 1e3
    failed = sum((p[1] for p in parts), Counter())
    row = {"kills": args.kills, "whole": len(pauses), "failed": failed}
    if len(pauses):
        row["longest_pause_ms"] = middle_and_tail(pauses) | {"most": float(pauses.max())}
    return row


def main() -> None:
    if sys.argv[1:2] == ["stand-in"]:
        return asyncio.run(stand_in(int(sys.argv[2])))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, nargs="+", default=[100, 400, 1600])
    parser.add_argument("--ways", nargs="+", default=["direct", "router", "kept"])
    parser.add_argument("--kills", type=int, default=0, help="how often the router is killed")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--client-processes", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--gap", type=float, default=0.03, help="seconds between two tokens")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    resource.setrlimit(
        resource.RLIMIT_NOFILE, (8192, resource.getrlimit(resource.RLIMIT_NOFILE)[1])
    )
    ports = [args.port + 2 + i for i in range(args.workers)]
    workers = [subprocess.Popen([sys.executable, __file__, "stand-in", str(p)]) for p in ports]
    time.sleep(1)
    routers = {"router": Router(args.port, ports), "kept": Router(args.port + 1, ports, "--keep")}
    rows = []
    try:
        for router in routers.values():
            router.wait()
        with multiprocessing.get_context("spawn").Pool(args.client_processes) as pool:
            for run, streams, way in itertools.product(range(args.runs), args.streams, args.ways):
                router = routers.get(way, routers["router"])
                if args.kills and way != "direct":
                    got = kills(pool, router, streams, args)
                    router.wait()
                elif args.kills:
                    continue
                else:
                    targets = ports if way == "direct" else [router.port]
                    got = load(pool, router, targets, streams, args)
                rows.append({"streams": streams, "way": way, "run": run + 1} | got)
                print(json.dumps(rows[-1]), flush=True)
    finally:
        for router in routers.values():
            router.stop()
        for worker in workers:
            worker.kill()
            worker.wait()
    from common import environment

    result = {"environment": environment("cpu"), "cores": os.cpu_count()}
    result |= {"options": vars(args) | {"out": str(args.out)}, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
