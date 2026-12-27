"""One address in front of several flux servers, each with a GPU of its own.

    python -m flux.router --workers 127.0.0.1:8001 127.0.0.1:8002

Requests go where `routing.py` says. A worker that stops answering gets no more of them until its
/health works again. If it had not begun to answer a request, another worker takes that over. An
answer that breaks off halfway stays broken, because the client has already seen its beginning.
"""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import threading
from collections.abc import Sequence

from .kv_cache import Key
from .routing import Router, Routing, prefix_keys
from .web import BadRequest, HttpServer, JsonHandler

TOKEN_BYTES = 4
"""A usual token of English text. The router has no tokenizer and measures prompts in bytes."""

TRIES = 2
"""How many workers may fail while they have a request. It could be what makes them fail, and must
not take down all of them."""


def prompt_keys(body: dict, key_tokens: int) -> tuple[list[Key], int]:
    """What identifies the start of the prompt, and about how many tokens the prompt has."""
    prompt = body.get("prompt")
    if isinstance(prompt, list) and all(type(token) is int for token in prompt):
        return prefix_keys(prompt, key_tokens), len(prompt)
    # The tools come first, as they do in the prompt that the model sees.
    text = prompt or [body.get("tools"), body.get("messages")]
    data = json.dumps(text).encode()
    return prefix_keys(data, key_tokens * TOKEN_BYTES), len(data) // TOKEN_BYTES


class Fleet:
    """The workers, and which of them are up. Its methods may be called from any thread."""

    def __init__(
        self, addresses: Sequence[str], routing: Routing, check_every: float = 1.0, **options: int
    ) -> None:
        self.addresses = list(addresses)
        self.router = Router(len(addresses), routing, **options)
        self.ids = itertools.count()
        self.lock = threading.Lock()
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
            return self.router.choose(request_id, keys, tokens)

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


def make_handler(fleet: Fleet, patience: float = 600.0) -> type[JsonHandler]:
    """`patience` is how long a worker may stay silent before the router gives up on an answer."""

    class Handler(JsonHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                workers = fleet.state()
                up = any(worker["up"] for worker in workers)
                return self.reply(200 if up else 503, {"workers": workers})
            self.route(b"", {})

        def do_POST(self) -> None:
            try:
                raw = self.read_raw()
                body = self.parse(raw)
            except BadRequest as error:
                return self.fail(400, str(error))
            self.route(raw, body)

        def route(self, raw: bytes, body: dict) -> None:
            keys, tokens = prompt_keys(body, fleet.router.key_tokens)
            request_id, failures = next(fleet.ids), 0
            while failures < TRIES:
                worker = fleet.choose(request_id, keys, tokens)
                if worker is None:
                    break
                try:
                    connection = http.client.HTTPConnection(fleet.addresses[worker], timeout=5)
                    try:
                        connection.connect()
                    except OSError:  # it never saw the request, so this is not a failure of it
                        fleet.set_up(worker, False)
                        continue
                    with connection.sock:
                        connection.sock.settimeout(patience)
                        if self.forward(connection, worker, request_id, raw):
                            return
                    failures += 1
                    fleet.set_up(worker, False)
                finally:
                    fleet.finished(worker, request_id)
            self.fail(503, "no worker could answer")

        def forward(
            self, connection: http.client.HTTPConnection, worker: int, request_id: int, raw: bytes
        ) -> bool:
            """Pass the answer on while it arrives. False if there was none."""
            try:
                headers = {"Content-Type": "application/json"} if raw else {}
                connection.request(self.command, self.path, raw or None, headers)
                response = connection.getresponse()
            except TimeoutError:
                self.fail(504, "the worker took too long")
                return True
            except (OSError, http.client.HTTPException):
                return False
            with response:  # closes the connection for real, so that the worker can stop
                if response.status >= 500:
                    return False
                fleet.answering(worker, request_id)
                self.pass_on(response, fleet.addresses[worker])
            return True

        def pass_on(self, response: http.client.HTTPResponse, address: str) -> None:
            try:
                self.send_response(response.status)
                for name in ("Content-Type", "Content-Length", "Cache-Control"):
                    if value := response.headers.get(name):
                        self.send_header(name, value)
                self.send_header("X-Flux-Worker", address)
                self.end_headers()
                while piece := response.read1(65_536):
                    self.wfile.write(piece)
            except (OSError, http.client.HTTPException):
                pass  # either side is gone, and closing both connections tells the other one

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
