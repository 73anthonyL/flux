"""What the server and the router share about HTTP."""

from __future__ import annotations

import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 8 * 2**20
MOST_DISCARDED = 8 * MAX_BODY_BYTES
"""How much of a body that is too long is read before the answer that says so."""


NOTICE = 3.0
"""Seconds in which a router learns that a server is leaving. It asks every second."""


class HttpServer(ThreadingHTTPServer):
    request_queue_size = 256  # the default of 5 refuses clients that arrive in a burst
    daemon_threads = True

    def __init__(self, *args: object) -> None:
        self.open, self.lock = 0, threading.Lock()
        self.leaving = self.refusing = False
        super().__init__(*args)

    def process_request(self, *args: object) -> None:
        with self.lock:  # and not in the new thread, which `serve_until_told` could overlook
            self.open += 1
        super().process_request(*args)

    def process_request_thread(self, *args: object) -> None:
        try:
            super().process_request_thread(*args)
        finally:
            with self.lock:
                self.open -= 1

    def serve_until_told(self, grace: float = 60.0) -> None:
        """Until SIGTERM, which is how a program is asked to end, for example to be replaced by a
        newer one. Then /health says so for a moment, in which requests are still taken, and what
        has begun may end. /health answers until then, or a router would take this for a server
        that is frozen, and hang up on it."""

        def finish() -> None:
            time.sleep(NOTICE)
            self.refusing = True
            deadline = time.monotonic() + grace
            while self.open and time.monotonic() < deadline:
                time.sleep(0.02)
            self.shutdown()
            while self.open and time.monotonic() < deadline:  # who came at the last moment
                time.sleep(0.02)

        finishing = threading.Thread(target=finish, name="finish")

        def leave(*_: object) -> None:
            if not self.leaving:
                self.leaving = True
                finishing.start()

        signal.signal(signal.SIGTERM, leave)
        try:
            self.serve_forever()
            finishing.join()
        except KeyboardInterrupt:
            pass
        self.server_close()


class BadRequest(ValueError):
    pass


class JsonHandler(BaseHTTPRequestHandler):
    def read_raw(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            # Closing a connection with unread data resets it, and the answer may be lost.
            left = min(length, MOST_DISCARDED)
            while left > 0 and (data := self.rfile.read1(min(left, 65_536))):
                left -= len(data)
            raise BadRequest("missing or oversized body")
        return self.rfile.read(length)

    @staticmethod
    def parse(raw: bytes) -> dict:
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError) as error:
            raise BadRequest("the body is not valid JSON") from error
        if not isinstance(body, dict):
            raise BadRequest("the body must be a JSON object")
        return body

    def reply(self, status: int, body: dict) -> None:
        self.reply_text(status, json.dumps(body), "application/json")

    def reply_text(self, status: int, text: str, kind: str, worker: str | None = None) -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        if worker:
            self.send_header("X-Flux-Worker", worker)
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status: int, message: str) -> None:
        self.reply(status, {"error": {"message": message, "type": "invalid_request_error"}})

    def log_message(self, *args: object) -> None:
        pass
