"""What the server and the router share about HTTP."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 8 * 2**20


class HttpServer(ThreadingHTTPServer):
    request_queue_size = 256  # the default of 5 refuses clients that arrive in a burst
    daemon_threads = True


class BadRequest(ValueError):
    pass


class JsonHandler(BaseHTTPRequestHandler):
    def read_raw(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            raise BadRequest("missing or oversized body")
        return self.rfile.read(length)

    @staticmethod
    def parse(raw: bytes) -> dict:
        try:
            body = json.loads(raw)
        except ValueError as error:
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
