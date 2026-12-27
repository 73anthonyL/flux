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
import http.client
import itertools
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

from .kv_cache import Key
from .monitor import write
from .routing import Router, Routing, prefix_keys
from .web import BadRequest, HttpServer, JsonHandler

TOKEN_BYTES = 4
"""A usual token of English text. The router has no tokenizer and measures prompts in bytes."""

TRIES = 2
"""How many workers may fail while they have a request. It could be what makes them fail, and must
not take down all of them."""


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
        self, addresses: Sequence[str], routing: Routing, check_every: float = 1.0, **options: int
    ) -> None:
        self.addresses = list(addresses)
        self.router = Router(len(addresses), routing, **options)
        self.ids = itertools.count()
        self.lock = threading.Lock()
        self.sent, self.failed = [0] * len(addresses), [0] * len(addresses)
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
            except (OSError, http.client.HTTPException):
                up = False
            finally:
                connection.close()
            self.set_up(i, up)

    def set_up(self, i: int, up: bool) -> None:
        with self.lock:
            self.router.set_up(i, up)

    def choose(self, request_id: int, keys: Sequence[Key], tokens: int) -> int | None:
        with self.lock:
            chosen = self.router.choose(request_id, keys, tokens)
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
        return "\n".join(lines) + "\n"


class ClientGone(Exception):
    pass


@dataclass
class Answer:
    """What a client has of a streamed answer."""

    events: int = 0
    tokens: list[int] | None = field(default_factory=list)
    """The tokens behind these events, or None if a worker did not report them."""


def make_handler(fleet: Fleet, patience: float = 600.0) -> type[JsonHandler]:
    """`patience` is how long a worker may stay silent before the router gives up on an answer."""

    class Handler(JsonHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                workers = fleet.state()
                up = any(worker["up"] for worker in workers)
                return self.reply(200 if up else 503, {"workers": workers})
            if self.path == "/metrics":
                return self.reply_text(200, fleet.metrics(), "text/plain; version=0.0.4")
            self.route({})

        def do_POST(self) -> None:
            try:
                body = self.parse(self.read_raw())
            except BadRequest as error:
                return self.fail(400, str(error))
            self.route(body)

        def route(self, body: dict) -> None:
            keys, tokens = prompt_keys(body, fleet.router.key_tokens)
            request_id, failures = next(fleet.ids), 0
            answer = Answer()
            while failures < TRIES and answer.tokens is not None:
                if body.get("stream"):
                    body["answer_so_far"] = answer.tokens or body.get("answer_so_far", [])
                worker = fleet.choose(request_id, keys, tokens)
                if worker is None:
                    break
                connection = http.client.HTTPConnection(fleet.addresses[worker], timeout=5)
                try:
                    try:
                        connection.connect()
                    except OSError:  # it never saw the request, so this is not a failure of it
                        fleet.failure(worker)
                        continue
                    connection.sock.settimeout(patience)
                    if self.forward(connection, worker, request_id, body, answer):
                        return
                    failures += 1
                    fleet.failure(worker)
                except ClientGone:
                    return  # closing the connection tells the worker
                finally:
                    connection.close()
                    fleet.finished(worker, request_id)
            if not answer.events:
                self.fail(503, "no worker could answer")

        def forward(
            self,
            connection: http.client.HTTPConnection,
            worker: int,
            request_id: int,
            body: dict,
            answer: Answer,
        ) -> bool:
            """Pass an answer on. False if the worker failed before the end of it."""
            try:
                posted = self.command == "POST"
                headers = {"Content-Type": "application/json"} if posted else {}
                raw = json.dumps(body).encode() if posted else None
                connection.request(self.command, self.path, raw, headers)
                with connection.getresponse() as response:
                    if response.status >= 500:
                        return False
                    fleet.answering(worker, request_id)
                    kind = response.headers.get("Content-Type", "")
                    if kind == "text/event-stream":
                        return self.pass_events_on(response, fleet.addresses[worker], answer)
                    text = response.read().decode()
            except TimeoutError:
                if not answer.events:
                    self.fail(504, "the worker took too long")
                return True
            except (OSError, http.client.HTTPException):
                return False
            if not answer.events:
                self.reply_text(response.status, text, kind, fleet.addresses[worker])
            return True

        def start_events(self, address: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Flux-Worker", address)
            self.end_headers()

        def pass_events_on(
            self, response: http.client.HTTPResponse, address: str, answer: Answer
        ) -> bool:
            """A worker that takes over goes through the tokens so far again. That makes the same
            events, which the client already has."""
            position, tokens, reported = 0, [], None
            for line in response:
                if not line.endswith(b"\n"):
                    return False
                if line.startswith(b": ["):
                    reported = json.loads(line[2:])
                if not line.startswith(b"data: "):
                    continue  # an empty line ends each event
                end = line.strip() == b"data: [DONE]"
                position += 1
                if position > answer.events:
                    try:
                        if not answer.events:  # so another worker can still start from nothing
                            self.start_events(address)
                        self.wfile.write(line + b"\n")
                    except OSError as error:
                        raise ClientGone from error
                    answer.events = position
                if end:
                    return True
                if reported is None:
                    answer.tokens = None
                elif answer.tokens is not None:
                    tokens += reported
                    answer.tokens = max(answer.tokens, tokens, key=len)
                reported = None
            return False

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", nargs="+", required=True, metavar="HOST:PORT")
    parser.add_argument("--routing", type=Routing, choices=[*Routing], default=Routing.LEAST_WORK)
    parser.add_argument(
        "--cache-tokens", type=int, default=65_536, help="how many tokens each worker can cache"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    fleet = Fleet(args.workers, args.routing, cache_tokens=args.cache_tokens)
    server = HttpServer((args.host, args.port), make_handler(fleet))
    up = sum(worker["up"] for worker in fleet.state())
    print(f"http://{args.host}:{args.port}/v1, {up} of {len(args.workers)} workers are up")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
