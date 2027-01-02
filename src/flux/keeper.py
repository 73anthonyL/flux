"""Lets the router die without a client noticing.

    python -m flux.router --workers ... --keep

Two processes share the work. The keeper accepts the clients, passes them on, and holds a copy of
every connection. The router does everything else. A connection ends when the last process that has
it closes it, so killing the router closes none. The keeper then starts another router, hands it all
the copies, and that one goes on.

It has to know what each client already has, to the byte. Two sources say so together:

    the journal   the router writes down what it is about to do, before it does it. This is memory
                  of the system and not of the process, so it stays when the process dies
    the system    counts the bytes that were sent and received on a connection

What the journal has beyond that count was never sent, and goes first. Then a worker writes the rest
of the answer, as it does when another worker dies. In the meantime, new clients wait in the queue
of the system, which belongs to the keeper.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import mmap
import os
import secrets
import selectors
import signal
import socket
import struct
import sys
import termios
import time
import traceback
from collections import Counter, deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import NoReturn

from .monitor import write
from .router import Answer, ClientGone, Gateway, announce

CONTINUE = b"HTTP/1.1 100 Continue\r\n\r\n"
LAST = b"data: [DONE]\n\n"

RECORD = struct.Struct("<cI")
CAME, ADMITTED, WENT, SO_FAR, ENDED = b"i", b"a", b"o", b"s", b"e"
EVENTS = struct.Struct("<II")  # how many, and the length of what the worker said about them

MESSAGE = struct.Struct("<cQ")
TAKE = b"+"  # from the keeper: this connection is yours, with its journal
READY, REPLACE, LET_GO = b"r", b"=", b"-"  # from the router, the second with a new journal

MOST_DEATHS = 3
"""So many routers in a row may die soon after they took a connection over. One of the requests
could be what kills them, and must not take down every router to come."""
SOON = 3.0
"""Seconds after which a router is no longer believed to die of what it took over."""
ROOM = 64 * 1024
"""Bytes of a journal. When it is full it is replaced, without the part of the answer that went."""


class CannotCount(OSError):
    """The system does not say how much of an answer it has."""


def given(connection: socket.socket) -> int | None:
    """How many bytes the system was given to send since the connection began, by any process. None
    if that is not certain yet. On macOS it only is when the client's system has all of them."""
    if sys.platform == "linux":
        while True:
            # Between these calls, bytes can move from those that wait to those that arrived.
            arrived = linux_count(connection, 120)
            waiting = ask(connection, termios.TIOCOUTQ)
            if linux_count(connection, 120) == arrived:
                return arrived + waiting
    info = mac_info(connection)
    (waiting,), (sent, again) = (
        struct.unpack_from("I", info, 32),
        struct.unpack_from("QQ", info, 64),
    )
    return None if waiting or again else sent


def taken(connection: socket.socket) -> int:
    """How many bytes from the client were taken out of the system's queue, by any process."""
    while True:
        # A client that sends right now must not change the difference.
        waiting = ask(connection, termios.FIONREAD)
        if sys.platform == "linux":
            came = linux_count(connection, 128)
        else:
            came = struct.unpack_from("Q", mac_info(connection), 88)[0]
        if ask(connection, termios.FIONREAD) == waiting:
            return came - waiting


def ask(connection: socket.socket, what: int) -> int:
    return struct.unpack("i", fcntl.ioctl(connection, what, b"\0" * 4))[0]


def linux_count(connection: socket.socket, offset: int) -> int:
    """From `struct tcp_info`: 120 is `tcpi_bytes_acked`, and 128 is `tcpi_bytes_received`."""
    info = connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 136)
    if len(info) < 136:
        raise CannotCount("this kernel is too old to count the bytes of a connection")
    return struct.unpack_from("Q", info, offset)[0]


def mac_info(connection: socket.socket) -> bytes:
    """`struct tcp_connection_info`. At 32 are the bytes that wait, at 64, 72 and 88 those that were
    sent, sent again and received."""
    if sys.platform != "darwin":
        raise CannotCount(f"on {sys.platform}, nobody counts the bytes of a connection")
    return connection.getsockopt(socket.IPPROTO_TCP, 0x106, 112)  # TCP_CONNECTION_INFO


async def given_for_sure(connection: socket.socket, seconds: float = 2.0) -> int | None:
    deadline = time.monotonic() + seconds
    while (count := given(connection)) is None and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    return count


def check_that_counting_works() -> None:
    """Some sandboxes that look like Linux leave these numbers at zero, and then answers would be
    sent twice. So this tries it, with bytes that were read and bytes that were not."""
    counts = []
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        socket.create_connection(server.getsockname()) as client,
        server.accept()[0] as ours,
    ):
        client.sendall(b"1234567")
        ours.recv(3, socket.MSG_WAITALL)
        for read in (True, False):
            ours.sendall(b"12345")
            if read:
                client.recv(5, socket.MSG_WAITALL)
            deadline = time.monotonic() + 2
            while (count := given(ours)) is None and time.monotonic() < deadline:
                time.sleep(0.001)
            counts.append(count)
        counts.append(taken(ours))
    if counts != [5, 10, 3]:
        raise CannotCount(f"this system counts 5, 10 and 3 bytes as {counts}")


@dataclass
class Past:
    """What has happened on a connection."""

    came: bytes = b""
    """All that the client has sent."""
    total: int = 0
    """How many bytes of the answer went to the client, or are about to."""
    went: bytes = b""
    """The last of these, if this was read from a journal. It does not have those before."""
    events: int = 0
    reports: list[bytes | None] = field(default_factory=list)
    """What the workers said about the tokens behind each event."""
    told_to_go_on: bool = False
    """Whether the client was asked for the body of its request."""
    admitted: bool = False
    """Whether the client may ask for this. Nobody checks its key again after that."""
    complete: bool = False
    ended: bool = False

    @property
    def tokens(self) -> list[int] | None:
        """None if a worker did not say all of them. Then nobody can go on."""
        if not all(self.reports):
            return None
        return [token for some in json.loads(b"[%b]" % b",".join(self.reports)) for token in some]

    def goes(self, data: bytes, reports: Sequence[bytes | None]) -> None:
        self.total += len(data)
        self.events += len(reports)
        self.reports += reports
        if data == CONTINUE:
            self.told_to_go_on = True
        else:  # without events, it is a whole answer at once
            self.complete = not reports or data.endswith(LAST)

    def as_json(self) -> bytes:
        """Without what the client has sent, and for when all of the answer has gone."""
        state = {name: getattr(self, name) for name in self.KEPT}
        state["reports"] = [(report or b"").decode() for report in self.reports]
        return json.dumps(state).encode()

    KEPT = ("total", "events", "told_to_go_on", "admitted", "complete")

    def from_json(self, data: bytes) -> None:
        state = json.loads(data)
        self.reports = [report.encode() for report in state["reports"]]
        for name in self.KEPT:
            setattr(self, name, state[name])


class Journal:
    """What happened on one connection, in memory that outlives the process.

    The number at the start says how many bytes of records follow. It changes after the record is
    there, so half a record never counts. The file is only a name for the memory, by which another
    process can have it, too."""

    def __init__(self, file: int) -> None:
        self.file = file
        self.memory = mmap.mmap(file, os.fstat(file).st_size)
        self.number = memoryview(self.memory)[:8].cast("Q")
        self.size = self.number[0]

    def fits(self, size: int) -> bool:
        return self.number.nbytes + self.size + RECORD.size + size <= len(self.memory)

    def add(self, kind: bytes, *parts: bytes) -> None:
        size = sum(map(len, parts))
        at = self.number.nbytes + self.size
        RECORD.pack_into(self.memory, at, kind, size)
        at += RECORD.size
        for part in parts:
            self.memory[at : at + len(part)] = part
            at += len(part)
        self.size += RECORD.size + size
        self.number[0] = self.size

    def records(self) -> Iterator[tuple[bytes, bytes]]:
        at = self.number.nbytes
        end = at + self.size
        while at < end:
            kind, size = RECORD.unpack_from(self.memory, at)
            at += RECORD.size
            yield kind, self.memory[at : at + size]
            at += size

    def read(self) -> Past:
        past = Past()
        for kind, data in self.records():
            if kind == CAME:
                past.came += data
            elif kind == ADMITTED:
                past.admitted = True
            elif kind == ENDED:
                past.ended = True
            elif kind == SO_FAR:
                past.from_json(data)
            elif kind == WENT:
                events, size = EVENTS.unpack_from(data)
                reports, answer = data[EVENTS.size :][:size], data[EVENTS.size + size :]
                past.goes(answer, reports.split(b"\n") if events else [])
                past.went += answer
        return past

    def close(self) -> None:
        self.number.release()
        self.memory.close()
        os.close(self.file)


def shared_memory(size: int = ROOM) -> int:
    """A file without a name that is never on a disk. Only what is used of it takes memory."""
    if sys.platform == "linux":
        file = os.memfd_create("flux-journal")
    else:
        from _posixshmem import shm_open, shm_unlink  # as in multiprocessing.shared_memory

        name = f"/flux-{secrets.token_hex(8)}"
        file = shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        shm_unlink(name)
    os.ftruncate(file, size)
    return file


def written_anew(records: list[tuple[bytes, bytes]], more: int) -> Journal:
    """With these records, and room for as much again and `more`."""
    size = sum(RECORD.size + len(data) for _, data in records)
    journal = Journal(shared_memory(max(ROOM, 2 * (size + RECORD.size + more + 8))))
    for record in records:
        journal.add(*record)
    return journal


class Line:
    """The router's end of the connection to its keeper. Without a keeper it goes on alone."""

    def __init__(self, channel: socket.socket) -> None:
        self.channel = channel  # blocks, because what the router says must not get lost

    def say(self, kind: bytes, number: int = 0, *files: int) -> None:
        with contextlib.suppress(OSError):
            if files:
                socket.send_fds(self.channel, [MESSAGE.pack(kind, number)], files)
            else:
                self.channel.sendall(MESSAGE.pack(kind, number))


def hear(channel: socket.socket) -> tuple[bytes, int, list[int]] | None:
    """The next message, or None if there are no more because the other side has ended."""
    try:
        message, files, _, _ = socket.recv_fds(channel, MESSAGE.size, 2)
    except ConnectionResetError:
        return None
    return (*MESSAGE.unpack(message), files) if message else None


class KeptSocket(socket.socket):
    """A connection that writes down what happens on it."""

    def keep(self, line: Line, number: int, journal: Journal) -> None:
        self.line, self.number, self.journal = line, number, journal
        self.past = journal.read()

    def note(self, kind: bytes, *parts: bytes, waiting: int = 0) -> None:
        """`waiting` is how many bytes of the answer the system was not given yet."""
        size = sum(map(len, parts))
        if not self.journal.fits(size):
            short = [(CAME, self.past.came), (SO_FAR, self.past.as_json())]
            old, records = self.journal, [*self.journal.records()] if waiting else short
            self.journal = written_anew(records, size)
            # Nothing more is written to either of them before the keeper was sent the new one.
            self.line.say(REPLACE, self.number, self.journal.file)
            old.close()
        self.journal.add(kind, *parts)

    def recv(self, size: int, flags: int = 0) -> bytes:
        """It is written down before it is taken out of the system's queue."""
        data = super().recv(size, flags | socket.MSG_PEEK)
        if data:
            self.note(CAME, data, waiting=self.unsent())
            self.past.came += data
            super().recv(len(data))
        return data

    def unsent(self) -> int:
        return self.transport.get_write_buffer_size()


class KeptProtocol(asyncio.StreamReaderProtocol):
    """One connection, which the keeper has from its first moment to its last."""

    def __init__(self, gateway: KeptGateway, connection: KeptSocket, unsent: bytes) -> None:
        loop = asyncio.get_running_loop()
        self.connection, self.past, self.unsent = connection, connection.past, unsent
        self.again = self.past.admitted
        """Whether another router had begun with the answer."""
        self.ended = False
        reader = asyncio.StreamReader(loop=loop)
        reader.feed_data(self.past.came)

        async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await gateway.serve(reader, KeptWriter(writer, self))

        super().__init__(reader, serve, loop=loop)

    def connection_made(self, transport: asyncio.Transport) -> None:
        self.connection.transport = transport
        transport.write(self.unsent)  # before anything else. It is in the journal already
        super().connection_made(transport)

    def connection_lost(self, error: Exception | None) -> None:
        end(self.connection)
        self.ended = True
        self.connection.note(ENDED)
        self.connection.line.say(LET_GO, self.connection.number)
        self.connection.journal.close()
        super().connection_lost(error)


def end(connection: socket.socket) -> None:
    """Tell the client. Closing is not enough while another process has the connection as well."""
    with contextlib.suppress(OSError):
        connection.shutdown(socket.SHUT_RDWR)


class KeptWriter:
    """Writes down what it sends before it sends it."""

    def __init__(self, writer: asyncio.StreamWriter, protocol: KeptProtocol) -> None:
        self.writer, self.protocol = writer, protocol

    def __getattr__(self, name: str) -> object:
        return getattr(self.writer, name)

    def write(self, data: bytes, reports: Sequence[bytes | None] = ()) -> None:
        past = self.protocol.past
        if not data or self.protocol.ended or (data == CONTINUE and past.told_to_go_on):
            return
        said = b"\n".join(report or b"" for report in reports)
        head = EVENTS.pack(len(reports), len(said))
        connection = self.protocol.connection
        connection.note(WENT, head, said, data, waiting=connection.unsent())
        past.goes(data, reports)
        self.writer.write(data)


class KeptGateway(Gateway):
    """A router that another one can follow at any moment."""

    FILES = 4  # and the journal, which takes two

    def __init__(self, *args: object, line: Line, deaths: int, **options: object) -> None:
        super().__init__(*args, **options)
        self.line, self.deaths, self.taken_over = line, deaths, 0
        self.beginning: set[asyncio.Task] = set()

    def take(self, number: int, connection: int, journal: int) -> None:
        kept = KeptSocket(fileno=connection)
        kept.keep(self.line, number, Journal(journal))
        task = asyncio.get_running_loop().create_task(self.go_on(kept))
        self.beginning.add(task)
        task.add_done_callback(self.beginning.discard)

    async def go_on(self, connection: KeptSocket) -> None:
        """From where the router before this one was, or from the beginning."""
        unsent = b""
        try:
            if connection.journal.size:
                unsent = await self.finish(connection, connection.past)
                self.taken_over += 1
        except OSError as error:
            # An answer that breaks off is better than one with a hole, which nobody would see.
            print(f"a connection cannot go on: {error}", file=sys.stderr, flush=True)
            end(connection)
            self.line.say(LET_GO, connection.number)
            connection.journal.close()
            return connection.close()
        protocol = KeptProtocol(self, connection, unsent)
        await asyncio.get_running_loop().connect_accepted_socket(lambda: protocol, connection)

    @staticmethod
    async def finish(connection: KeptSocket, past: Past) -> bytes:
        """Do what was written down and not done: take what came, and return what has to go."""
        if past.ended:
            raise OSError("it has ended")
        if (more := len(past.came) - taken(connection)) > 0:
            socket.socket.recv(connection, more, socket.MSG_DONTWAIT)
        count = await given_for_sure(connection)
        if count is None or not past.total - len(past.went) <= count <= past.total:
            raise CannotCount("nobody knows how much of its answer the client has")
        return past.went[len(past.went) - (past.total - count) :]

    async def handle(self, reader: asyncio.StreamReader, writer: KeptWriter) -> None:
        if writer.get_extra_info("peername") is None:
            raise ClientGone
        if not writer.protocol.past.complete:  # or only the end had to be sent
            await super().handle(reader, writer)

    def admit(self, writer: KeptWriter, headers: dict[str, str]) -> None:
        if not writer.protocol.past.admitted:
            super().admit(writer, headers)
            writer.protocol.connection.note(ADMITTED)
            writer.protocol.past.admitted = True

    def begin(self, writer: KeptWriter) -> Answer:
        past = writer.protocol.past
        return Answer(past.events, past.tokens, taken_over=writer.protocol.again)

    def pass_on(self, writer: KeptWriter, data: bytes, reports: list[bytes | None]) -> None:
        writer.write(data, reports)

    def metrics(self) -> str:
        lines = [
            *write("counter", "flux_router_deaths_total", "Routers before this one.", self.deaths),
            *write("gauge", "flux_router_taken_over", "Clients they left behind.", self.taken_over),
        ]
        return super().metrics() + "\n".join(lines) + "\n"


async def follow(gateway: KeptGateway, address: tuple, grace: float) -> None:
    """The life of one router. It ends when the keeper closes the line, which it does to end it, or
    when it has died itself. Then another keeper will need the address, so this one makes room."""
    loop, stop, channel = asyncio.get_running_loop(), asyncio.Event(), gateway.line.channel

    def heard() -> None:
        if message := hear(channel):
            _, number, files = message
            gateway.take(number, *files)
        else:
            loop.remove_reader(channel)
            stop.set()

    gateway.watch_workers()
    gateway.line.say(READY)
    announce(gateway, *address[:2])
    loop.add_reader(channel, heard)
    await stop.wait()
    deadline = loop.time() + grace
    while (rest := gateway.beginning | gateway.open) and (left := deadline - loop.time()) > 0:
        await asyncio.wait(rest, timeout=left)


@dataclass
class Held:
    """A connection in the hands of the keeper."""

    connection: socket.socket
    journal: int
    deaths: int = 0

    def close(self) -> None:
        self.connection.close()
        os.close(self.journal)


class Keeper:
    """Holds the connections, and starts a router whenever there is none."""

    def __init__(self, make: Callable[..., KeptGateway], listening: socket.socket, grace: float):
        listening.setblocking(False)
        self.make, self.listening, self.grace = make, listening, grace
        self.address = listening.getsockname()
        self.held: dict[int, Held] = {}
        self.to_send: deque[int] = deque()
        """Which connections the router still has to be given."""
        self.accepted = self.deaths = 0
        self.stillborn = self.quick = 0
        """Deaths in a row: of routers that were never ready, and of those that did not last."""
        self.stopping = self.full = False

    def run(self) -> int:
        """Until SIGTERM or SIGINT, and then the end of the last answer. Returns the exit code."""
        wake, waker = socket.socketpair()
        waker.setblocking(False)
        signal.set_wakeup_fd(waker.fileno())
        for sign in (signal.SIGTERM, signal.SIGINT):
            # Ctrl-C reaches every router as well. They do the same, and wait for the keeper's word.
            signal.signal(sign, lambda *_: None)
        while True:
            ours, its = socket.socketpair()
            router = os.fork()
            if not router:
                signal.set_wakeup_fd(-1)
                for mine in (ours, wake, waker, self.listening, *self.held.values()):
                    mine.close()  # it is given those that it needs
                self.be_router(its)
            its.close()
            ready_at = self.look_after(ours, wake)
            ours.close()
            code = os.waitstatus_to_exitcode(os.waitpid(router, 0)[1])
            if self.stopping and (code == 0 or not self.held):
                return 0
            self.deaths += 1
            about = f"the router ended with code {code}, {len(self.held)} connections go on"
            print(about, file=sys.stderr, flush=True)
            self.stillborn = 0 if ready_at else self.stillborn + 1
            if self.stillborn > MOST_DEATHS:
                return 1  # no client had anything to do with it
            if ready_at:
                self.suspect(time.monotonic() - ready_at < SOON)

    def suspect(self, soon: bool) -> None:
        """Give up on those that were there every time."""
        self.quick = self.quick + 1 if soon else 1
        for number, held in [*self.held.items()]:
            held.deaths = held.deaths + 1 if self.quick > 1 else 1
            if held.deaths > MOST_DEATHS:
                self.held.pop(number).close()

    def be_router(self, channel: socket.socket) -> NoReturn:
        code = 1
        try:
            gateway = self.make(line=Line(channel), deaths=self.deaths)
            asyncio.run(follow(gateway, self.address, self.grace))
            code = 0
        except Exception:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)

    def look_after(self, channel: socket.socket, wake: socket.socket) -> float | None:
        """Until the router is dead. Returns since when it was ready, if it ever was."""
        channel.setblocking(False)  # two that wait for each other would wait forever
        self.to_send = deque(self.held)
        ready_at, told, listens = None, False, False
        with selectors.DefaultSelector() as selector:
            selector.register(wake, selectors.EVENT_READ)
            selector.register(channel, selectors.EVENT_READ)
            while True:
                self.send(channel)
                if self.stopping and not self.to_send and not told:
                    with contextlib.suppress(OSError):
                        channel.shutdown(socket.SHUT_WR)
                    told = True
                both = selectors.EVENT_READ | selectors.EVENT_WRITE
                selector.modify(channel, both if self.to_send else selectors.EVENT_READ)
                # Those that nobody has time for wait in the queue of the system.
                may = bool(ready_at) and not (self.stopping or self.to_send or self.full)
                if may and not listens:
                    selector.register(self.listening, selectors.EVENT_READ)
                elif listens and not may:
                    selector.unregister(self.listening)
                listens = may
                events = Counter()
                for key, event in selector.select():
                    events[key.fileobj] |= event  # on macOS, reading and writing come separately
                if wake in events and wake.recv(4096) and not self.stopping:
                    self.stopping = True
                    if listens:
                        selector.unregister(self.listening)
                    self.listening.close()
                    listens = False
                elif self.listening in events:
                    self.accept()
                if events[channel] & selectors.EVENT_READ:
                    if not (message := hear(channel)):
                        return ready_at
                    if message[0] == READY:
                        ready_at = time.monotonic()
                    self.heard(*message)

    def accept(self) -> None:
        """Everybody who waits. On macOS, no more than 128 can."""
        while True:
            try:
                connection, _ = self.listening.accept()
            except ConnectionError:
                continue  # that one has left already
            except BlockingIOError:
                return
            except OSError:  # no more files, until somebody leaves
                self.full = bool(self.held)
                return
            try:
                self.held[self.accepted] = Held(connection, shared_memory())
            except OSError:
                connection.close()
                self.full = bool(self.held)
                return
            self.to_send.append(self.accepted)
            self.accepted += 1

    def send(self, channel: socket.socket) -> None:
        with contextlib.suppress(OSError):  # it is full, or the router is dead
            while self.to_send:
                number = self.to_send[0]
                if held := self.held.get(number):
                    files = [held.connection.fileno(), held.journal]
                    socket.send_fds(channel, [MESSAGE.pack(TAKE, number)], files)
                self.to_send.popleft()

    def heard(self, kind: bytes, number: int, files: list[int]) -> None:
        if kind == REPLACE and files:
            os.close(self.held[number].journal)
            self.held[number].journal = files[0]
        elif kind == LET_GO:
            self.held.pop(number).close()
            self.full = False


def keep(make: Callable[..., KeptGateway], host: str, port: int, grace: float = 30.0) -> int:
    """`make` gives a new gateway. It is called in the process of every new router."""
    check_that_counting_works()
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    return Keeper(
        make, socket.create_server((host, port), family=family, backlog=4096), grace
    ).run()
