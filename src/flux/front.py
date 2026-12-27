"""The demo page without a GPU: a recording, the score, and where the live servers are.

Whoever opens the page gets it from here at once. Only a visitor who presses the button wakes the
machine with the GPU, and not every program that follows a link.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .score import read, total

PAGE = Path(__file__).with_name("demo.html")
RECORDING = Path(__file__).with_name("demo_recording.json")
HTML, JSON = "text/html; charset=utf-8", "application/json"


def shared(path: str, live: str, score: Callable[[], dict]) -> tuple[int, bytes, str] | None:
    """What the page needs from whoever serves it. `live` is the address of the servers, or empty
    if they are here."""
    if path == "/":
        return 200, PAGE.read_bytes(), HTML
    if path == "/about":
        about = {"live": live, "score": score(), "recording": RECORDING.exists()}
        return 200, json.dumps(about).encode(), JSON
    if path == "/recording" and RECORDING.exists():
        return 200, RECORDING.read_bytes(), JSON
    return None


class Front:
    """A WSGI application."""

    FRESH = 5.0
    """For how many seconds the score is not read again."""

    def __init__(
        self,
        folder: Path,
        live: str,
        hours: float | None = None,
        refresh: Callable[[], None] = lambda: None,
    ) -> None:
        """`refresh` makes files visible that another machine has written to `folder`."""
        self.folder, self.live, self.hours, self.refresh = folder, live.rstrip("/"), hours, refresh
        self.lock = threading.Lock()
        self.latest: tuple[float, list[dict]] = (-self.FRESH, [])

    def score(self) -> dict:
        with self.lock:
            if time.monotonic() - self.latest[0] >= self.FRESH:
                self.refresh()
                self.latest = (time.monotonic(), read(self.folder))
            return total(self.latest[1], self.hours)

    def __call__(self, environ: dict, start_response: Callable) -> Iterable[bytes]:
        found = None
        if environ["REQUEST_METHOD"] in ("GET", "HEAD"):
            found = shared(environ.get("PATH_INFO") or "/", self.live, self.score)
        status, data, kind = found or (404, b"not found", "text/plain")
        headers = [("Content-Type", kind), ("Content-Length", str(len(data)))]
        start_response("200 OK" if status == 200 else "404 Not Found", headers)
        return [] if environ["REQUEST_METHOD"] == "HEAD" else [data]
