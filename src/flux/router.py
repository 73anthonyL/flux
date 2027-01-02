"""One address in front of several flux servers, each with a GPU of its own.

    python -m flux.router --workers 127.0.0.1:8001 127.0.0.1:8002

Requests go where `routing.py` says. A worker that stops answering gets no more of them until its
/health works again, and another worker takes over what it had not finished.

That includes answers of which the client already has the beginning. Workers report the tokens
behind every event they stream, and the other worker goes on after those. Writing the answer again
with the same seed would not do. In float16 the rounding depends on what else is in the batch, and
most sampled answers soon come out differently.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import http.client
import itertools
import json
import resource
import signal
import threading
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .kv_cache import Key
from .limits import Limits, Refused, read_keys
from .monitor import write
from .routing import Full, Router, Routing, prefix_keys
from .web import MAX_BODY_BYTES, MOST_DISCARDED, BadRequest, JsonHandler

TOKEN_BYTES = 4
"""A usual token of English text. The router has no tokenizer and measures prompts in bytes."""

TRIES = 2
"""How many workers may fail while they have a request. It could be what makes them fail, and must
not take down all of them."""


SILENT = 3
"""After so many checks without any answer, a worker counts as frozen, and others take over what it
has not finished. One missed check only means that it gets nothing new. It may just be busy."""


MAX_BODY = MAX_BODY_BYTES - 2**20
"""Leaves room for the tokens of an unfinished answer, which are added for the next worker."""

OUR_OWN = {errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM, errno.EADDRNOTAVAIL}
"""Errors when connecting that say something about this machine and nothing about the worker."""


def prompt_keys(body: dict, key_tokens: int) -> tuple[list[Key], int]:
    """What identifies the start of the prompt, and about how many tokens the prompt has."""
    prompt, version = body.get("prompt"), str(body.get("model") or "")
    if isinstance(prompt, list) and all(type(t) is int and 0 <= t < 2**31 for t in prompt):
        return prefix_keys(prompt, key_tokens, version), len(prompt)
    # The tools come first, as they do in the prompt that the model sees.
    text = prompt or [body.get("tools"), body.get("messages")]
    data = json.dumps(text).encode()
    return prefix_keys(data, key_tokens * TOKEN_BYTES, version), len(data) // TOKEN_BYTES


class Fleet:
    """The workers, and which of them are up. Its methods may be called from any thread."""

    def __init__(
        self,
        addresses: Sequence[str],
        routing: Routing,
        check_every: float = 1.0,
        **options: int | None,
    ) -> None:
        self.addresses = list(addresses)
        self.router = Router(len(addresses), routing, **options)
        self.ids = itertools.count()
        self.lock = threading.Lock()
        self.sent, self.failed = [0] * len(addresses), [0] * len(addresses)
        self.turned_away = 0
        self.missed = [0] * len(addresses)
        self.on_silence: Callable[[int], None] = lambda i: None
        self.check_every = check_every
        self.closing = threading.Event()
        self.check()
        self.thread = threading.Thread(target=self._watch, name="health", daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.closing.set()
        self.thread.join()

    def _watch(self) -> None:
        while not self.closing.wait(self.check_every):
            self.check()

    def check(self) -> None:
        for i, address in enumerate(self.addresses):
            connection = http.client.HTTPConnection(address, timeout=2)
            try:
                connection.request("GET", "/health")
                up = connection.getresponse().status == 200
            except (OSError, http.client.HTTPException) as error:
                if getattr(error, "errno", None) in OUR_OWN:
                    continue
                up = None
            finally:
                connection.close()
            self.heard(i, up)

    def heard(self, i: int, up: bool | None) -> None:
        """Whether a worker wants requests, or None if it did not answer."""
        with self.lock:
            self.missed[i] = self.missed[i] + 1 if up is None else 0
            self.router.set_up(i, bool(up))
        if self.missed[i] == SILENT:
            self.on_silence(i)

    def choose(self, request_id: int, keys: Sequence[Key], tokens: int, begun: bool) -> int | None:
        with self.lock:
            try:
                chosen = self.router.choose(request_id, keys, tokens, begun)
            except Full:
                self.turned_away += 1
                raise
            if chosen is not None:
                self.sent[chosen] += 1
            return chosen

    def failure(self, i: int) -> None:
        with self.lock:
            self.failed[i] += 1
            self.router.set_up(i, False)

    def answering(self, i: int, request_id: int) -> None:
        with self.lock:
            self.router.answering(i, request_id)

    def finished(self, i: int, request_id: int) -> None:
        with self.lock:
            self.router.finished(i, request_id)

    def state(self) -> list[dict]:
        with self.lock:
            return [
                {
                    "address": address,
                    "up": worker.up,
                    "unfinished": len(worker.unfinished),
                    "unread_tokens": sum(worker.unread.values()),
                }
                for address, worker in zip(self.addresses, self.router.workers, strict=True)
            ]

    def metrics(self) -> str:
        state = self.state()

        def each(values: Sequence[float]) -> dict[str, float]:
            return {
                f'worker="{address}"': value
                for address, value in zip(self.addresses, values, strict=True)
            }

        metrics = [
            ("gauge", "worker_up", "1 if it gets requests.", [int(w["up"]) for w in state]),
            ("gauge", "unfinished", "Requests now.", [w["unfinished"] for w in state]),
            ("gauge", "unread_tokens", "Estimated.", [w["unread_tokens"] for w in state]),
            ("counter", "sent_total", "Requests so far.", self.sent),
            ("counter", "failures_total", "Requests with no answer.", self.failed),
        ]
        lines = [
            line
            for kind, name, about, values in metrics
            for line in write(kind, f"flux_router_{name}", about, each(values))
        ]
        about = "Requests for which no worker had room."
        lines += write("counter", "flux_router_turned_away_total", about, self.turned_away)
        return "\n".join(lines) + "\n"


class ClientGone(Exception):
    pass


class WorkerFailed(Exception):
    pass


BROKEN = (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError)
"""What reading from a connection raises if the other side stops halfway or sends nonsense."""


@dataclass
class Answer:
    """What a client has of a streamed answer."""

    events: int = 0
    tokens: list[int] | None = field(default_factory=list)
    """The tokens behind these events, or None if a worker did not report them."""
    heard: float = 0.0
    """When the client got the latest event."""
    pauses: list[float] = field(default_factory=list)
    """How long the client waited for the next event, for every time that a worker failed."""
    cut: bool = False
    """Whether a worker failed, and none has written anything since."""
    complete: bool = False
    left: bool = False
    """Whether the client has left before the end."""
    taken_over: bool = False
    """Whether another router began it, see keeper.py. So it is never turned away."""

    def reached(self, now: float) -> None:
        """The client gets the next event."""
        if self.cut:
            self.pauses.append(now - self.heard)
        self.heard, self.cut = now, False

    def learn(self, reports: list[bytes | None]) -> None:
        """Remember what a worker said about its events before it failed."""
        if None in reports:
            self.tokens = None
        elif self.tokens is not None:
            tokens = [token for report in reports for token in json.loads(report)]
            self.tokens = max(self.tokens, tokens, key=len)


async def read_head(reader: asyncio.StreamReader) -> tuple[list[str], dict[str, str]]:
    """The first line of an HTTP message, in its three parts, and the headers in lower case."""
    first, *lines = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
    parts = first.split(" ", 2)
    if len(parts) < 2:
        raise ValueError("this is not HTTP")
    pairs = (line.partition(":") for line in lines if line)
    return parts, {name.strip().lower(): value.strip() for name, _, value in pairs}


class Listener:
    """HTTP for many clients in one thread, because most of their connections only wait."""

    MOST_BYTES = MAX_BODY
    """The longest body of a request."""
    FILES = 2
    """How many an answer takes: the client and whoever writes it."""

    def __init__(self, patience: float = 600.0, limits: Limits | None = None) -> None:
        """`patience` is how long whoever writes an answer may stay silent before we give up."""
        self.patience, self.limits = patience, limits or Limits()
        self.open: set[asyncio.Task] = set()
        # The rest is for the checks, and to refuse clients politely.
        files = resource.getrlimit(resource.RLIMIT_NOFILE)[0] - 64
        self.most_open = max(1, files // self.FILES)

    async def listen(self, host: str, port: int) -> asyncio.Server:
        return await asyncio.start_server(self.serve, host, port, backlog=4096)

    def admit(self, writer: asyncio.StreamWriter, headers: dict[str, str]) -> None:
        """Raises Refused if this client may not ask for anything now."""
        self.admitted(self.limits.admit(headers, writer.get_extra_info("peername")[0]), headers)

    def admitted(self, who: str, headers: dict[str, str]) -> None:
        """This client may send this request. For subclasses, which may still refuse it."""

    async def own(self, method: str, path: str) -> tuple[int, bytes, str] | None:
        """The answer to what needs nobody else, or None."""
        return None

    async def route(self, writer: asyncio.StreamWriter, method: str, path: str, raw: bytes) -> None:
        """Answer everything else."""
        raise NotImplementedError

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One request. Every connection carries only one."""
        task = asyncio.current_task()
        self.open.add(task)
        try:
            if len(self.open) > self.most_open:
                self.fail(writer, 503, "too many connections")
                return await self.hear_out(reader)
            await self.handle(reader, writer)
        except BadRequest as error:
            self.fail(writer, 400, str(error))
        except Refused as error:
            self.fail(writer, error.status, str(error), error.wait)
        except (*BROKEN, ClientGone):
            pass  # nobody is there to be told
        finally:
            try:
                writer.close()
                async with asyncio.timeout(min(self.patience, 60)):
                    await writer.wait_closed()  # when the client has read everything
            except OSError:
                pass
            finally:
                writer.transport.abort()  # does nothing if it is closed
                self.open.discard(task)

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async with asyncio.timeout(60):
            (method, path, *_), headers = await read_head(reader)
            raw = await self.read_body(reader, writer, headers) if method == "POST" else b""
        if method not in ("GET", "POST"):
            return self.fail(writer, 405, "only GET and POST are supported")
        if method == "POST":
            self.admit(writer, headers)
        if own := await self.own(method, path):
            self.reply(writer, *own)
        else:
            await self.unless_gone(reader, self.route(writer, method, path, raw))

    @staticmethod
    async def hear_out(reader: asyncio.StreamReader, seconds: float = 1.0) -> None:
        """Let a client that was refused finish its request. If the connection closes before that,
        it breaks for the client, who then may not see why."""
        async with asyncio.timeout(seconds):
            while await reader.read(65_536):
                pass

    @staticmethod
    async def unless_gone(reader: asyncio.StreamReader, work: Coroutine) -> None:
        """Do the work, but stop if the client closes its connection. Without this, a worker would
        go on for somebody who left before the answer began."""

        async def gone() -> None:
            with contextlib.suppress(OSError):
                while await reader.read(65_536):
                    pass

        tasks = [asyncio.ensure_future(work), asyncio.ensure_future(gone())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if tasks[0].done():
                tasks[0].result()  # raises what it raised
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def read_body(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, headers: dict[str, str]
    ) -> bytes:
        value = headers.get("content-length", "")
        length = int(value) if value.isdecimal() else 0
        waiting = headers.get("expect", "").lower() == "100-continue"
        if not 0 < length <= self.MOST_BYTES:
            # Closing a connection with unread data resets it, and the answer may be lost.
            left = 0 if waiting else min(length, MOST_DISCARDED)
            while left > 0 and (data := await reader.read(65_536)):
                left -= len(data)
            raise BadRequest("missing or oversized body")
        if waiting:
            writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        return await reader.readexactly(length)

    def reply(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        data: bytes,
        kind: str = "application/json",
        worker: str = "",
    ) -> None:
        writer.write(self.head(status, kind, worker, len(data)) + data)

    def fail(
        self, writer: asyncio.StreamWriter, status: int, message: str, wait: int | None = None
    ) -> None:
        """`wait` is after how many seconds it may be worth to ask again."""
        error = {"error": {"message": message, "type": "invalid_request_error"}}
        data = json.dumps(error).encode()
        writer.write(self.head(status, "application/json", "", len(data), wait) + data)

    @staticmethod
    def head(
        status: int, kind: str, worker: str = "", length: int | None = None, wait: int | None = None
    ) -> bytes:
        lines = [f"HTTP/1.1 {status} {http.client.responses.get(status, '')}"]
        lines += [f"Content-Type: {kind}", "Connection: close"]
        lines += [f"X-Flux-Worker: {worker}"] if worker else []
        lines += [f"Retry-After: {wait}"] if wait else []
        lines += ["WWW-Authenticate: Bearer"] if status == 401 else []
        lines += ["Cache-Control: no-cache"] if length is None else [f"Content-Length: {length}"]
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


class Gateway(Listener):
    """The router over HTTP."""

    names_workers = False
    """Whether a streamed answer says, in comments that clients ignore, which worker writes."""
    WAIT = 30.0
    """How many seconds an answer that was cut off waits if no worker is up."""

    def __init__(self, fleet: Fleet, patience: float = 600.0, limits: Limits | None = None) -> None:
        super().__init__(patience, limits)
        self.fleet = fleet
        self.to_workers: list[set[asyncio.WriteTransport]] = [set() for _ in fleet.addresses]

    async def listen(self, host: str, port: int) -> asyncio.Server:
        self.watch_workers()
        return await super().listen(host, port)

    def watch_workers(self) -> None:
        loop = asyncio.get_running_loop()
        self.fleet.on_silence = lambda i: loop.call_soon_threadsafe(self.hang_up, i)

    def hang_up(self, worker: int) -> None:
        """On a worker that is frozen. Whoever waits for it then goes to another one."""
        for transport in self.to_workers[worker]:
            transport.abort()

    async def own(self, method: str, path: str) -> tuple[int, bytes, str] | None:
        if (method, path) == ("GET", "/health"):
            workers = self.fleet.state()
            up = any(worker["up"] for worker in workers)
            text = json.dumps({"workers": workers})
            return 200 if up else 503, text.encode(), "application/json"
        if (method, path) == ("GET", "/metrics"):
            return 200, self.metrics().encode(), "text/plain; version=0.0.4"
        return None

    def metrics(self) -> str:
        return self.fleet.metrics()

    def begin(self, writer: asyncio.StreamWriter) -> Answer:
        """What this client already has of its answer."""
        return Answer()

    def pass_on(
        self, writer: asyncio.StreamWriter, data: bytes, reports: list[bytes | None]
    ) -> None:
        """Send events to the client. `reports` has what the worker said about each of them."""
        writer.write(data)

    def ended(self, answer: Answer) -> None:
        """An answer is over, complete or not. For subclasses."""

    async def route(self, writer: asyncio.StreamWriter, method: str, path: str, raw: bytes) -> None:
        answer = self.begin(writer)
        try:
            await self.answer(writer, method, path, raw, answer)
        except (ClientGone, asyncio.CancelledError):
            answer.left = True
            raise
        finally:
            self.ended(answer)

    async def answer(
        self, writer: asyncio.StreamWriter, method: str, path: str, raw: bytes, answer: Answer
    ) -> None:
        def read() -> tuple[dict, list[Key], int]:
            if b"\0" in raw:  # Python would also read UTF-16
                raise BadRequest("the body must be in UTF-8")
            body = JsonHandler.parse(raw) if raw else {}
            try:
                return body, *prompt_keys(body, self.fleet.router.key_tokens)
            except RecursionError as error:
                raise BadRequest("the body is nested too deeply") from error

        # A long prompt takes milliseconds, in which nobody else would get their tokens.
        body, keys, tokens = await asyncio.to_thread(read) if len(raw) > 100_000 else read()
        raw = self.limits.shorten(body, raw) if raw else raw
        request_id, failures, now = next(self.fleet.ids), 0, asyncio.get_running_loop().time
        deadline = None
        while failures < TRIES and answer.tokens is not None:
            message = raw
            if body.get("stream"):
                # Added at the end, where it counts more than an earlier one. Writing the whole body
                # again would hold up everybody else for a long prompt.
                begun = json.dumps(answer.tokens or body.get("answer_so_far", []))
                message = raw.rstrip()[:-1] + b',"answer_so_far":%s}' % begun.encode()
            try:
                worker = self.fleet.choose(
                    request_id, keys, tokens, begun=failures > 0 or answer.taken_over
                )
            except Full:
                return self.fail(writer, 429, "all servers are busy, try again later", wait=1)
            if worker is None:
                # Nobody is up. Half an answer is worth waiting for one that comes back.
                deadline = deadline or now() + self.WAIT
                if not (answer.events or answer.taken_over) or now() > deadline:
                    break
                await asyncio.sleep(0.1)
                continue
            connection = None
            try:
                try:
                    host, port = self.fleet.addresses[worker].rsplit(":", 1)
                    async with asyncio.timeout(5):
                        connection = await asyncio.open_connection(host.strip("[]"), int(port))
                    self.to_workers[worker].add(connection[1].transport)
                except OSError as error:  # it never saw the request, which cannot be the reason
                    if error.errno in OUR_OWN:
                        break
                    self.fleet.failure(worker)
                    continue
                try:
                    message = self.request(method, path, self.fleet.addresses[worker], message)
                    return await self.forward(
                        connection, message, writer, worker, request_id, answer
                    )
                except WorkerFailed:
                    failures += 1
                    answer.cut = answer.events > 0
                    self.fleet.failure(worker)
            finally:
                if connection:
                    self.to_workers[worker].discard(connection[1].transport)
                    connection[1].close()  # which also tells the worker if the client has left
                self.fleet.finished(worker, request_id)
        if not answer.events:
            self.fail(writer, 503, "no worker could answer")

    @staticmethod
    def request(method: str, path: str, address: str, raw: bytes) -> bytes:
        """In HTTP 1.0, so that the answer comes as it is and not in chunks."""
        lines = [f"{method} {path} HTTP/1.0", f"Host: {address}"]
        lines += ["Content-Type: application/json", f"Content-Length: {len(raw)}"] if raw else []
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + raw

    async def forward(
        self,
        connection: tuple[asyncio.StreamReader, asyncio.StreamWriter],
        message: bytes,
        writer: asyncio.StreamWriter,
        worker: int,
        request_id: int,
        answer: Answer,
    ) -> None:
        """Pass an answer on. Raises WorkerFailed if there is no end of it."""
        reader, to_worker = connection
        address = self.fleet.addresses[worker]
        try:
            async with asyncio.timeout(self.patience) as limit:
                to_worker.write(message)
                (_, status, *_), headers = await read_head(reader)
                if int(status) >= 500:
                    raise WorkerFailed
                self.fleet.answering(worker, request_id)
                kind = headers.get("content-type", "")
                if kind == "text/event-stream":
                    return await self.pass_events_on(reader, writer, address, answer, limit)
                length = headers.get("content-length")
                data = await (reader.readexactly(int(length)) if length else reader.read())
        except TimeoutError:
            if not answer.events:
                self.fail(writer, 504, "the worker took too long")
            return
        except BROKEN as error:
            raise WorkerFailed from error
        if not answer.events:
            self.reply(writer, int(status), data, kind, address)

    async def pass_events_on(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        address: str,
        answer: Answer,
        limit: asyncio.Timeout,
    ) -> None:
        """A worker that takes over goes through the tokens so far again. That makes the same
        events, which the client already has."""
        now = asyncio.get_running_loop().time
        reports: list[bytes | None] = []  # of the tokens behind each event, not parsed yet
        named = not self.names_workers
        rest = b""
        try:
            while data := await reader.read(65_536):
                limit.reschedule(now() + self.patience)
                *events, rest = (rest + data).split(b"\n\n")
                new, fresh = [], []
                for event in events:
                    report = None
                    if event.startswith(b": ["):
                        report, _, event = event.partition(b"\n")
                    if not event.startswith(b"data: "):
                        continue
                    reports.append(report and report[2:])
                    if len(reports) > answer.events:
                        if not answer.events:  # so another worker can still start from nothing
                            new.append(self.head(200, "text/event-stream", address))
                        if not named:
                            new.append(b": worker %s\n\n" % address.encode())
                            named = True
                        new += event, b"\n\n"
                        fresh.append(reports[-1])
                        answer.events += 1
                        answer.reached(now())
                    if event == b"data: [DONE]":
                        answer.complete = True
                        return self.pass_on(writer, b"".join(new), fresh)
                self.pass_on(writer, b"".join(new), fresh)
                try:
                    await writer.drain()  # which waits if the client does not keep up
                except OSError as error:
                    raise ClientGone from error
        except BROKEN as error:
            answer.learn(reports)
            raise WorkerFailed from error
        answer.learn(reports)
        raise WorkerFailed


async def run(gateway: Gateway, host: str, port: int, grace: float = 30.0) -> None:
    """Until SIGTERM or SIGINT. Then no new connections, but the open ones may end in peace."""
    server = await gateway.listen(host, port)
    announce(gateway, host, port)
    stop = asyncio.Event()
    for sign in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sign, stop.set)
    await stop.wait()
    server.close()
    if gateway.open:
        await asyncio.wait(gateway.open, timeout=grace)


def announce(gateway: Gateway, host: str, port: int) -> None:
    workers = gateway.fleet.state()
    up = sum(worker["up"] for worker in workers)
    print(f"http://{host}:{port}/v1, {up} of {len(workers)} workers are up", flush=True)


def raise_file_limit() -> None:
    """Every stream takes two files, and the usual limit on Linux is 1,024."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 65_536 if hard == resource.RLIM_INFINITY else min(hard, 65_536)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, wanted), hard))


def add_limits(parser: argparse.ArgumentParser) -> None:
    add = parser.add_argument_group("limits for clients").add_argument
    add("--api-keys", type=Path, metavar="FILE", help="a name and a key on every line")
    add("--per-minute", type=float, help="requests of one client, by key or else by address")
    add("--burst", type=int, default=10, help="as many may come at once")
    add("--most-tokens", type=int, help="the longest answer that a client may ask for")
    add("--client-header", help="where a proxy in front puts the client's address")


def limits_from(args: argparse.Namespace) -> Limits:
    keys = read_keys(args.api_keys) if args.api_keys else None
    return Limits(keys, args.per_minute, args.burst, args.most_tokens, args.client_header)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", nargs="+", required=True, metavar="HOST:PORT")
    parser.add_argument("--routing", type=Routing, choices=[*Routing], default=Routing.LEAST_WORK)
    parser.add_argument(
        "--cache-tokens", type=int, default=65_536, help="how many tokens each worker can cache"
    )
    parser.add_argument(
        "--most-each",
        type=int,
        help="unfinished requests a worker may have; more are turned away with status 429",
    )
    parser.add_argument(
        "--grace", type=float, default=30.0, help="seconds that open answers get after SIGTERM"
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="hold the connections in a second process, so that clients survive if this one dies",
    )
    add_limits(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    raise_file_limit()
    options = {"cache_tokens": args.cache_tokens, "most_each": args.most_each}
    if args.keep:
        from .keeper import KeptGateway, keep

        # Every router makes its own, because threads and event loops do not survive a fork.
        def make(**kept: object) -> Gateway:
            fleet = Fleet(args.workers, args.routing, **options)
            return KeptGateway(fleet, limits=limits_from(args), **kept)

        raise SystemExit(keep(make, args.host, args.port, args.grace))
    gateway = Gateway(Fleet(args.workers, args.routing, **options), limits=limits_from(args))
    asyncio.run(run(gateway, args.host, args.port, args.grace))


if __name__ == "__main__":
    main()
