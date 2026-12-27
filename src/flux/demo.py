"""A page where anybody can kill a server in the middle of an answer and watch the answer go on.

    python -m flux.demo --model DIR --servers 2

This starts the servers and the router, and starts a server again whenever one ends. With `--score`
it remembers how many answers were cut off and what became of them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from .front import shared
from .limits import Refused
from .router import (
    BROKEN,
    Answer,
    Fleet,
    Gateway,
    add_limits,
    limits_from,
    raise_file_limit,
    read_head,
    run,
)
from .routing import Routing
from .score import Score

TOPICS = (
    *("rain", "bridges", "bread", "clocks", "whales", "maps", "salt", "trains"),
    *("bees", "glass", "paper", "tides", "chess", "tea", "snow", "music"),
)


class Nobody:
    """Stands in for the connection of a client that does not care about the answer."""

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        pass


class Team:
    """The processes of the servers."""

    def __init__(self, commands: Sequence[Sequence[str]], pause: float = 1.0) -> None:
        """A server that ends is started again, but not sooner than `pause` after its last start."""
        self.commands, self.pause = commands, pause
        self.processes = [subprocess.Popen(command) for command in commands]
        self.started = [time.monotonic()] * len(commands)
        self.starts = [1] * len(commands)
        self.closing = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="team", daemon=True)
        self.thread.start()

    def _watch(self) -> None:
        while not self.closing.wait(0.1):
            for i, process in enumerate(self.processes):
                rested = time.monotonic() - self.started[i] > self.pause
                if process.poll() is not None and rested:
                    self.processes[i] = subprocess.Popen(self.commands[i])
                    self.started[i] = time.monotonic()
                    self.starts[i] += 1

    def kill(self, i: int) -> None:
        """With SIGKILL, which gives it no chance to finish or to say goodbye."""
        self.processes[i].kill()

    def close(self) -> None:
        self.closing.set()
        self.thread.join()
        for process in self.processes:
            process.terminate()
        for process in self.processes:
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class Demo(Gateway):
    """The router, with a page and a way to kill its servers."""

    names_workers = True
    REST = 5.0
    """Seconds between two kills, so that one visitor cannot keep the servers down for all."""

    def __init__(
        self, fleet: Fleet, team: Team, score: Score | None = None, **options: object
    ) -> None:
        super().__init__(fleet, **options)
        self.team, self.killed_at = team, -self.REST
        self.score = score or Score()
        self.crowd: set[asyncio.Task] = set()
        self.latest: tuple[float, bytes] = (-1.0, b"")
        self.asking = asyncio.Lock()

    async def own(self, method: str, path: str) -> tuple[int, bytes, str] | None:
        if method == "GET" and (found := shared(path, "", self.score.total)):
            return found
        if (method, path) == ("GET", "/state"):
            return 200, await self.state(), "application/json"
        if method == "POST":
            self.still_open()
        if method == "POST" and path.startswith("/kill/"):
            self.kill(path.removeprefix("/kill/"))
            return 200, b"{}", "application/json"
        if (method, path) == ("POST", "/crowd"):
            self.gather()
            return 200, b"{}", "application/json"
        return await super().own(method, path)

    @staticmethod
    def head(*args: object, **options: object) -> bytes:
        """The page may come from another address, see front.py. There is nothing to steal here: no
        visitor has a name or a cookie."""
        head = Gateway.head(*args, **options)
        return head[:-2] + b"Access-Control-Allow-Origin: *\r\n\r\n"

    def still_open(self) -> None:
        if not self.score.total()["open"]:
            message = "the GPU time for today is used up, it starts again at midnight UTC"
            raise Refused(503, message)

    def ended(self, answer: Answer) -> None:
        if answer.complete:
            self.score.add("answers")
        if not answer.pauses and not answer.cut:
            return  # no server died while it wrote this answer
        self.score.mine["pauses"] += [round(pause, 3) for pause in answer.pauses]
        if answer.complete or (answer.left and not answer.cut):
            self.score.add("rescued")  # it went on, to its end or until the reader had enough
        else:
            self.score.add("left" if answer.left else "lost")

    def kill(self, which: str) -> None:
        up = [worker["up"] for worker in self.fleet.state()]
        if not which.isdecimal() or int(which) >= len(up):
            raise Refused(404, "there is no such server")
        if not up[int(which)] or sum(up) < 2:
            raise Refused(409, "one server has to stay, so wait until the other is back")
        if (wait := self.killed_at + self.REST - time.monotonic()) > 0:
            raise Refused(429, "somebody has just killed a server, wait a moment", wait)
        self.killed_at = time.monotonic()
        self.team.kill(int(which))
        self.score.add("kills")

    def gather(self) -> None:
        """Sixteen more questions at once. They come from here, because a browser has at most six
        connections to one address, and the buttons and the numbers need some of them."""
        if self.crowd:
            raise Refused(409, "the other readers are still here")
        system = "You explain things to curious children, in simple words and with one example."
        for topic in TOPICS:
            messages = [{"role": "system", "content": system}]
            messages += [{"role": "user", "content": f"Tell me about {topic}."}]
            body = {"messages": messages, "stream": True, "max_tokens": 200, "temperature": 0.7}
            work = self.route(Nobody(), "POST", "/v1/chat/completions", json.dumps(body).encode())
            self.crowd.add(task := asyncio.create_task(work))
            task.add_done_callback(self.crowd.discard)

    async def state(self) -> bytes:
        """What every server does now. Asked once for all visitors, a few times per second."""
        async with self.asking:
            if time.monotonic() - self.latest[0] > 0.2:
                servers = await asyncio.gather(*map(self.look, range(len(self.fleet.addresses))))
                state = {"servers": servers, "crowd": len(self.crowd), "score": self.score.total()}
                self.latest = (time.monotonic(), json.dumps(state).encode())
        return self.latest[1]

    async def look(self, i: int) -> dict:
        known = self.fleet.state()[i] | {"starts": self.team.starts[i], "now": None}
        host, port = known["address"].rsplit(":", 1)
        try:
            async with asyncio.timeout(1):
                reader, writer = await asyncio.open_connection(host, int(port))
                try:
                    writer.write(self.request("GET", "/state", known["address"], b""))
                    _, headers = await read_head(reader)
                    known["now"] = json.loads(
                        await reader.readexactly(int(headers["content-length"]))
                    )
                finally:
                    writer.close()
        except BROKEN:
            pass  # it is down, or still starting
        return known


async def keep(score: Score, every: float = 5.0) -> None:
    """Writes the score down, again and again, because the machine may be switched off anytime."""
    try:
        while True:
            await asyncio.to_thread(score.save, score.written())
            await asyncio.sleep(every)
    finally:
        score.save(score.written())


async def serve(demo: Demo, host: str, port: int) -> None:
    keeping = asyncio.create_task(keep(demo.score))
    try:
        await run(demo, host, port)
    finally:
        keeping.cancel()
        await asyncio.gather(keeping, return_exceptions=True)


def free_ports(count: int) -> list[int]:
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind(("127.0.0.1", 0))
        return [probe.getsockname()[1] for probe in probes]
    finally:
        for probe in probes:
            probe.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="All other options, such as --model, go to `python -m flux.server`.",
    )
    parser.add_argument("--servers", type=int, default=2)
    parser.add_argument("--most-each", type=int, default=64, help="requests at one server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--score", type=Path, metavar="FOLDER", help="where to keep the score")
    parser.add_argument("--hours", type=float, help="for how long it may run per day, in UTC")
    add_limits(parser)
    args, others = parser.parse_known_args()
    raise_file_limit()
    ports = free_ports(args.servers)
    command = [sys.executable, "-m", "flux.server", *others]
    team = Team([[*command, "--port", str(port)] for port in ports])
    try:
        addresses = [f"127.0.0.1:{port}" for port in ports]
        fleet = Fleet(addresses, Routing.LEAST_WORK, check_every=0.5, most_each=args.most_each)
        demo = Demo(fleet, team, Score(args.score, args.hours), limits=limits_from(args))
        try:
            asyncio.run(serve(demo, args.host, args.port))
        finally:
            fleet.close()  # before its servers end, which it would try to report
    finally:
        team.close()


if __name__ == "__main__":
    main()
