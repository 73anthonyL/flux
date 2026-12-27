"""Who may use the router, how often, and for how long an answer."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path


class Refused(Exception):
    def __init__(self, status: int, message: str, wait: float | None = None) -> None:
        super().__init__(message)
        self.status, self.wait = status, wait and math.ceil(wait)


def digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


def read_keys(path: Path) -> dict[str, str]:
    """From a file with a name and a key on every line."""
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if not lines or any(len(line) != 2 for line in lines):
        raise ValueError(f"{path} must have a name and a key on every line")
    return {key: name for name, key in lines}


class Limits:
    """Every client has a bucket that holds up to `burst` requests and fills up again at
    `per_minute`. So a short burst is fine, and in the long run nobody gets more than their rate."""

    MOST_CLIENTS = 10_000

    def __init__(
        self,
        keys: Mapping[str, str] | None = None,
        per_minute: float | None = None,
        burst: int = 10,
        most_tokens: int | None = None,
        client_header: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`keys` maps each key to the name of its owner; without any, everybody may ask.
        `client_header` is where a proxy in front of the router puts the address of the client."""
        # Looking up the digest takes as long for a key that is nearly right as for any other.
        self.names = {digest(key): name for key, name in (keys or {}).items()}
        self.per_second = per_minute and per_minute / 60
        self.burst, self.most_tokens, self.clock = burst, most_tokens, clock
        self.client_header = client_header and client_header.lower()
        self.buckets: dict[str, tuple[float, float]] = {}  # what was left, and when

    def admit(self, headers: Mapping[str, str], address: str) -> str:
        """The name of the client. Raises Refused if there is none or it has asked too often."""
        if self.names:
            kind, _, key = headers.get("authorization", "").partition(" ")
            who = self.names.get(digest(key.strip())) if kind.lower() == "bearer" else None
            if who is None:
                raise Refused(401, "this server needs a valid API key")
        else:
            # Clients can write into the header too. What the proxy has added comes last.
            given = headers.get(self.client_header, "") if self.client_header else ""
            who = given.split(",")[-1].strip() or address
        if self.per_second:
            self._take(who)
        return who

    def _take(self, who: str) -> None:
        now = self.clock()
        if who not in self.buckets and len(self.buckets) >= self.MOST_CLIENTS:
            self._forget(now)
        left = self._left(who, now)
        if left < 1:
            raise Refused(429, "too many requests, slow down", (1 - left) / self.per_second)
        self.buckets.pop(who, None)  # so that the dictionary is in the order of last use
        self.buckets[who] = (left - 1, now)

    def _left(self, who: str, now: float) -> float:
        left, then = self.buckets.get(who, (self.burst, now))
        return min(self.burst, left + (now - then) * self.per_second)

    def _forget(self, now: float) -> None:
        """A full bucket is the same as none. If all are in use, the one unused for longest goes."""
        full = [who for who in self.buckets if self._left(who, now) >= self.burst]
        for who in full or [next(iter(self.buckets))]:
            del self.buckets[who]

    def shorten(self, body: Mapping, raw: bytes) -> bytes:
        """The request with a limit for the answer, if it has none. Refuses one that is too high."""
        if self.most_tokens is None:
            return raw
        given = [body.get(name) for name in ("max_completion_tokens", "max_tokens")]
        wanted = next((n for n in given if n is not None), None)
        if wanted is None:
            return raw.rstrip()[:-1] + b',"max_tokens":%d}' % min(256, self.most_tokens)
        if isinstance(wanted, int) and wanted > self.most_tokens:
            raise Refused(400, f"max_tokens can be at most {self.most_tokens} here")
        return raw  # what is not a number is for the server to refuse
