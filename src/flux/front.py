"""The public side of the demo: the page, a recording, the score, and a door to the servers.

The machine with the GPU costs money for as long as somebody asks it something, and anybody can send
anything to a public address. So only this small program has one. It wakes the GPU for visitors who
press a button and not for programs that follow links, passes on no more than the page needs, and
nothing once the time for the day is used up.
"""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import os
import time
import traceback
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

from .limits import Refused
from .router import BROKEN, Listener, read_head
from .score import Score, read, total
from .web import BadRequest, JsonHandler

PAGE = Path(__file__).with_name("demo.html")
RECORDING = Path(__file__).with_name("demo_recording.json")
HTML, JSON = "text/html; charset=utf-8", "application/json"
ASK = "/v1/chat/completions"
BUTTONS = ("/crowd", "/kill/0", "/kill/1")
USED_UP = "the GPU time for today is used up, it starts again at midnight UTC"


def shared(path: str, score: dict, door: bool = False) -> tuple[int, bytes, str] | None:
    """What the page needs from whoever serves it. With a `door`, the servers may be asleep."""
    if path == "/":
        return 200, PAGE.read_bytes(), HTML
    if path == "/about":
        about = {"door": door, "score": score, "recording": RECORDING.exists()}
        return 200, json.dumps(about).encode(), JSON
    if path == "/recording" and RECORDING.exists():
        return 200, RECORDING.read_bytes(), JSON
    return None


async def pieces(reader: asyncio.StreamReader, headers: dict[str, str]) -> AsyncIterator[bytes]:
    """The body of an answer, as it comes. The connection closes after it."""
    if headers.get("transfer-encoding", "").lower() != "chunked":
        while data := await reader.read(65_536):
            yield data
        return
    while size := int((await reader.readline()).partition(b";")[0], 16):
        yield await reader.readexactly(size)
        await reader.readexactly(2)


class Front(Listener):
    MOST_BYTES = 16_384
    LONGEST = 4_000
    """Characters of a question."""
    FRESH = 5.0
    """For how many seconds the score is not read again."""
    STALE = 60.0
    """After so many seconds without a score nobody knows how long the GPU ran: the door shuts."""
    AWAKE = 180.0
    """For how many seconds after the last press of a button the servers are asked how they are.
    Being asked keeps them running."""

    def __init__(
        self,
        folder: Path,
        servers: str,
        hours: float | None = None,
        secret: Mapping[str, str] | None = None,
        refresh: Callable[[], None] = lambda: None,
        **options: object,
    ) -> None:
        """`servers` is the address of the demo, which should answer nobody without the headers in
        `secret`. `refresh` makes files visible that another machine has written to `folder`."""
        super().__init__(**{"patience": 140.0, **options})
        url = urlsplit(servers)
        self.host, self.secure = url.hostname, url.scheme == "https"
        self.port = url.port or (443 if self.secure else 80)
        self.secret, self.folder, self.hours, self.refresh = secret or {}, folder, hours, refresh
        self.mine, self.saved = Score(folder, gpu=False), 0
        self.seen: set[bytes] = set()
        self.salt = os.urandom(16)  # so that nobody can find out who the visitors were
        self.parts: list[dict] = []
        self.tried = self.known = self.pressed = -float("inf")
        self.latest: tuple[float, bytes] = (-float("inf"), b"")
        self.reading, self.asking = asyncio.Lock(), asyncio.Lock()

    async def stay(self, host: str, port: int) -> None:
        async with await self.listen(host, port) as server:
            await server.serve_forever()

    def admitted(self, who: str, headers: dict[str, str]) -> None:
        kind = headers.get("content-type", "").partition(";")[0].strip().lower()
        if kind != JSON:  # which a browser does not send for a page from somewhere else
            raise Refused(415, f"the body must be {JSON}")
        visitor = hashlib.blake2b(who.encode(), key=self.salt, digest_size=8).digest()
        if visitor not in self.seen and len(self.seen) < 100_000:
            self.seen.add(visitor)
            self.mine.add("visits")

    async def own(self, method: str, path: str) -> tuple[int, bytes, str] | None:
        if method == "GET":
            if path == "/state":
                return 200, await self.state(), JSON
            if found := shared(path, await self.score() if path == "/about" else {}, door=True):
                return found
        elif path in (ASK, "/start", *BUTTONS):
            if not (await self.score())["open"]:
                raise Refused(503, USED_UP)
            self.pressed = time.monotonic()
            return (200, b"{}", JSON) if path == "/start" else None
        raise Refused(404, "there is no such page")

    async def score(self) -> dict:
        async with self.reading:
            if time.monotonic() - self.tried >= self.FRESH:
                self.tried = time.monotonic()
                try:
                    self.parts = await asyncio.to_thread(self._read, self.mine.mine["visits"])
                    self.known = time.monotonic()
                except Exception:  # whatever the storage raises, the page has to work without it
                    traceback.print_exc()
        found = total(self.parts, self.hours)
        found["open"] &= time.monotonic() - self.known < self.STALE
        return found

    def _read(self, visits: int) -> list[dict]:
        if visits > self.saved:
            self.mine.save(self.mine.written())
            self.saved = visits
        self.refresh()
        return read(self.folder)

    async def state(self) -> bytes:
        """How the servers are. Asked once for all visitors, a few times per second."""
        score = await self.score()
        if not score["open"] or time.monotonic() - self.pressed > self.AWAKE:
            return json.dumps({"servers": [], "crowd": 0, "score": score, "asleep": True}).encode()
        async with self.asking:
            if time.monotonic() - self.latest[0] > 0.3:
                try:
                    state = await asyncio.to_thread(self._look)
                except (OSError, ValueError, http.client.HTTPException) as error:
                    raise Refused(503, "the servers do not answer yet", 1) from error
                self.latest = (time.monotonic(), state)
        return self.latest[1]

    def _look(self) -> bytes:
        kind = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
        connection = kind(self.host, self.port, timeout=self.patience)
        try:
            connection.request("GET", "/state", headers=dict(self.secret))
            reply = connection.getresponse()
            data = reply.read()
        finally:
            connection.close()
        if reply.status != 200:
            raise ValueError(f"status {reply.status}")
        json.loads(data)
        return data

    def checked(self, raw: bytes) -> bytes:
        """What the page asks, written again, so that nothing else can come through."""
        body = JsonHandler.parse(raw)
        messages = body.get("messages")
        message = messages[0] if isinstance(messages, list) and len(messages) == 1 else None
        if not isinstance(message, dict) or message.get("role") != "user":
            raise BadRequest("the demo takes one message, from the user")
        text = message.get("content")
        if not isinstance(text, str) or not 0 < len(text) <= self.LONGEST:
            raise BadRequest(f"the demo takes a question of 1 to {self.LONGEST} characters")
        try:
            text.encode()
        except UnicodeEncodeError as error:  # half of a pair, which no tokenizer can read
            raise BadRequest("the question is not valid Unicode") from error
        most, heat = body.get("max_tokens", 256), body.get("temperature", 0.7)
        if type(most) is not int or not 1 <= most <= (self.limits.most_tokens or 256):
            raise BadRequest(f"max_tokens can be 1 to {self.limits.most_tokens or 256} here")
        if type(heat) not in (int, float) or not 0 <= heat <= 2:
            raise BadRequest("temperature can be 0 to 2")
        asked = {"messages": [{"role": "user", "content": text}], "max_tokens": most}
        asked |= {"temperature": heat, "guess_ahead": body.get("guess_ahead") is not False}
        asked |= {"stream": True, "stream_options": {"include_usage": True}}
        return json.dumps(asked).encode()

    async def route(self, writer: asyncio.StreamWriter, method: str, path: str, raw: bytes) -> None:
        """Passes the text on as it comes, and of the headers only its type. The others are between
        the door and the cloud, which refuses an answer that has some of its own."""
        body = self.checked(raw) if path == ASK else b"{}"
        headers = {"Host": self.host, "Content-Type": JSON, "Content-Length": len(body)}
        headers |= {"Connection": "close"} | dict(self.secret)
        lines = [f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in headers.items())]
        begun, now = False, asyncio.get_running_loop().time
        to_servers = None
        try:
            async with asyncio.timeout(self.patience) as limit:
                reader, to_servers = await asyncio.open_connection(
                    self.host, self.port, ssl=self.secure or None
                )
                to_servers.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
                (_, status, *_), headers = await read_head(reader)
                head = self.head(int(status), headers.get("content-type", JSON))
                async for data in pieces(reader, headers):
                    # Without waiting for slow readers, for answers are short.
                    writer.write(data if begun else head + data)
                    begun = True
                    limit.reschedule(now() + self.patience)
        except BROKEN:
            pass
        finally:
            if to_servers:
                to_servers.close()  # which also tells the servers if the visitor has left
        if not begun:
            self.fail(writer, 503, "the servers do not answer", 1)
