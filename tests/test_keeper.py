"""The router is killed, again and again, and no client may notice."""

import asyncio
import contextlib
import errno
import json
import mmap
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tokenizers")
from flux import keeper  # noqa: E402
from flux.keeper import (  # noqa: E402
    ADMITTED,
    CAME,
    ENDED,
    EVENTS,
    SO_FAR,
    WENT,
    CannotCount,
    Held,
    Journal,
    KeptGateway,
    KeptSocket,
    KeptWriter,
    Line,
    Past,
    given,
    shared_memory,
    taken,
    written_anew,
)
from flux.limits import Limits  # noqa: E402
from flux.router import Fleet  # noqa: E402
from flux.routing import Routing  # noqa: E402
from flux.web import HttpServer  # noqa: E402

SOURCE = str(Path(__file__).parent.parent / "src")

if sys.platform not in ("linux", "darwin"):
    pytest.skip("only there the system counts bytes", allow_module_level=True)


class Writer(BaseHTTPRequestHandler):
    """A server that writes the tokens 0, 1, 2 and so on, and goes on where another one stopped."""

    gap = 0.0
    asked: list[dict] = []

    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(body)
        with contextlib.suppress(ConnectionError):  # from a router that was killed
            self.send_response(200)
            (self.stream if body.get("stream") else self.write_at_once)(body)

    def write_at_once(self, body: dict) -> None:
        time.sleep(self.gap * body["max_tokens"])
        text = json.dumps({"text": "a" * body["max_tokens"]}).encode()
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def stream(self, body: dict) -> None:
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(body["max_tokens"]):
            if i >= len(body["answer_so_far"]):
                time.sleep(self.gap)
            self.wfile.write(b": [%d]\ndata: word %d%s\n\n" % (i, i, b"." * body.get("pad", 0)))
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def writers() -> Iterator[type[Writer]]:
    """Two of them, with their addresses and with what they were asked."""

    class Mine(Writer):
        asked = []

    servers = [HttpServer(("127.0.0.1", 0), Mine) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    Mine.addresses = [f"127.0.0.1:{server.server_address[1]}" for server in servers]
    yield Mine
    for server in servers:
        server.shutdown()
        server.server_close()


def request(body: dict, *headers: str) -> bytes:
    raw = json.dumps(body).encode()
    lines = ["POST /v1/completions HTTP/1.1", f"Content-Length: {len(raw)}", *headers]
    return "\r\n".join(lines).encode() + b"\r\n\r\n" + raw


ASKED = request({"prompt": "a", "max_tokens": 4, "stream": True})


def events(reply: bytes) -> list[bytes]:
    head, _, body = reply.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 "), head
    return body.split(b"\n\n")


def whole(tokens: int, pad: int = 0) -> list[bytes]:
    return [*(b"data: word %d%s" % (i, b"." * pad) for i in range(tokens)), b"data: [DONE]", b""]


def wait_for(condition, seconds: float = 20):
    deadline = time.time() + seconds
    while not (result := condition()):
        assert time.time() < deadline
        time.sleep(0.01)
    return result


def pair() -> tuple[socket.socket, socket.socket]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        client = socket.create_connection(server.getsockname(), timeout=20)
        return client, server.accept()[0]


def receive(client: socket.socket, size: int) -> bytes:
    """MSG_WAITALL would do, but Linux ignores it for a connection that has a timeout."""
    data = b""
    while len(data) < size and (more := client.recv(size - len(data))):
        data += more
    return data


# The parts


def test_the_system_counts_what_any_process_sent_and_took():
    client, ours = pair()
    with client, ours:
        assert (given(ours), taken(ours)) == (0, 0)
        client.sendall(b"x" * 1000)
        wait_for(lambda: len(ours.recv(1000, socket.MSG_PEEK)) == 1000)
        assert taken(ours) == 0  # looking is not taking
        if not (child := os.fork()):
            ours.recv(400)
            ours.sendall(b"y" * 70_000)
            os._exit(0)
        assert len(receive(client, 70_000)) == 70_000
        os.waitpid(child, 0)
        assert wait_for(lambda: given(ours)) == 70_000
        assert taken(ours) == 400


@pytest.mark.skipif(sys.platform != "linux", reason="macOS only knows when all has arrived")
def test_bytes_that_wait_for_a_slow_client_count_as_well():
    client, ours = pair()
    with client, ours:
        ours.setblocking(False)
        sent = 0
        with contextlib.suppress(BlockingIOError):
            while True:
                sent += ours.send(b"x" * 50_000)
        assert given(ours) == sent


@pytest.mark.skipif(sys.platform != "darwin", reason="Linux knows it at any time")
def test_macos_does_not_guess_while_bytes_wait():
    client, ours = pair()
    with client, ours:
        ours.setblocking(False)
        sent = 0
        with contextlib.suppress(BlockingIOError):
            while True:
                sent += ours.send(b"x" * 50_000)
        assert given(ours) is None
        assert len(receive(client, sent)) == sent
        assert wait_for(lambda: given(ours)) == sent


def test_a_system_that_does_not_count_is_noticed(monkeypatch):
    keeper.check_that_counting_works()
    monkeypatch.setattr(keeper, "given", lambda connection: 0)
    with pytest.raises(CannotCount):
        keeper.check_that_counting_works()
    monkeypatch.undo()
    monkeypatch.setattr(keeper, "taken", lambda connection: 7)
    with pytest.raises(CannotCount):
        keeper.check_that_counting_works()
    with pytest.raises(CannotCount):
        keeper.keep(None, "127.0.0.1", 0)  # before it starts anything


class Broken(Journal):
    def add(self, kind: bytes, *parts: bytes) -> None:
        raise OSError("the process dies here")


def test_everything_is_written_down_before_it_happens():
    client, ours = pair()
    with client, KeptSocket(fileno=ours.detach()) as kept:
        client.sendall(b"request")
        wait_for(lambda: socket.socket.recv(kept, 7, socket.MSG_PEEK) == b"request")
        sent = []
        kept.keep(None, 0, Broken(shared_memory()))
        kept.transport = SimpleNamespace(get_write_buffer_size=lambda: 0)
        with pytest.raises(OSError, match="dies here"):
            kept.recv(100)
        assert taken(kept) == 0
        protocol = SimpleNamespace(past=kept.past, ended=False, connection=kept)
        with pytest.raises(OSError, match="dies here"):
            KeptWriter(SimpleNamespace(write=sent.append), protocol).write(b"answer")
        assert not sent
        kept.journal.close()


@pytest.mark.parametrize("waiting", [0, 7], ids=["all has gone", "some waits"])
def test_a_full_journal_is_replaced(waiting):
    client, ours = pair()
    hears, says = socket.socketpair()
    with client, hears, says, KeptSocket(fileno=ours.detach()) as kept:
        kept.keep(Line(says), 5, Journal(shared_memory(mmap.PAGESIZE)))
        room, big = len(kept.journal.memory), b"data: " + b"x" * 3_000 + b"\n\n"
        count = room // 3_000 + 3
        kept.note(CAME, ASKED)
        kept.past.came = ASKED
        for i in range(count):
            head = EVENTS.pack(1, len(b"[%d]" % i))
            kept.note(WENT, head, b"[%d]" % i, big, waiting=waiting)
            kept.past.goes(big, [b"[%d]" % i])
        kind, number, (file,) = keeper.hear(hears)
        assert (kind, number) == (keeper.REPLACE, 5)
        new = Journal(file)  # the keeper's, which has what was written since
        past = new.read()
        assert past.came == ASKED and past.events == count and past.tokens == [*range(count)]
        assert past.total == count * len(big)
        # What the system was not given yet must still be there.
        assert (past.went == big * count) if waiting else (len(past.went) < past.total)
        new.close()
        kept.journal.close()


def went(data: bytes, reports: bytes = b"", count: int = 0) -> tuple[bytes, bytes]:
    return WENT, EVENTS.pack(count, len(reports)) + reports + data


def test_a_journal_ends_where_its_writer_died():
    records = [
        (CAME, b"request"),
        (ADMITTED, b""),
        went(b"head\r\n\r\ndata: a\n\ndata: b\n\n", b"[1, 2]\n[3]", 2),
        went(b"data: c\n\n", b"[]", 1),
        went(b"data: [DONE]\n\n", b"", 1),
    ]
    journal = Journal(shared_memory())
    for n in range(len(records) + 1):
        if n:
            journal.add(*records[n - 1])
        # Half of the next record may be there already.
        end = 8 + journal.size
        journal.memory[end : end + 9] = b"i\x05\0\0\0half"
        other = Journal(os.dup(journal.file))
        past = other.read()
        other.close()
        assert past.came == (b"request" if n > 0 else b"")
        assert past.admitted == (n > 1)
        assert past.events == [0, 0, 0, 2, 3, 4][n]
        assert n == 5 or past.tokens == [[], [], [], [1, 2, 3], [1, 2, 3]][n]
        assert past.complete == (n == 5)
        assert past.total == len(past.went)
        short = written_anew([(CAME, past.came), (SO_FAR, past.as_json())], 0)
        told = short.read()
        assert told.total == past.total and told.went == b""
        for name in ("came", "admitted", "events", "complete", "told_to_go_on"):
            assert getattr(told, name) == getattr(past, name), name
        assert told.reports == [report or b"" for report in past.reports]
        short.close()
    assert [*journal.records()] == records
    journal.close()


def test_tokens_that_nobody_reported_are_not_made_up():
    past = Past()
    past.goes(b"data: a\n\n", [b"[1]"])
    assert past.tokens == [1]
    past.goes(b"data: b\n\n", [None])
    past.goes(b"data: c\n\n", [b"[3]"])
    assert past.tokens is None and past.events == 3


# One connection, and a router that dies at every possible moment


class Router:
    """One gateway in a thread, without a keeper. The test hands it connections."""

    def __init__(self, addresses: list[str], **options: object) -> None:
        self.fleet = Fleet(addresses, Routing.LEAST_WORK, check_every=1000)
        self.keeper, line = socket.socketpair()
        self.said: list[tuple[bytes, int, list[int]]] = []
        """To its keeper, who has to listen, or the router would wait for it."""
        threading.Thread(target=self.hear, daemon=True).start()
        self.loop = asyncio.new_event_loop()
        self.gateway = KeptGateway(self.fleet, line=Line(line), deaths=0, patience=5, **options)
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def hear(self) -> None:
        while message := keeper.hear(self.keeper):
            self.said.append(message)

    def take(self, ours: socket.socket, journal: int) -> None:
        self.loop.call_soon_threadsafe(self.gateway.take, 0, os.dup(ours.fileno()), os.dup(journal))

    def stop(self) -> None:
        wait_for(lambda: not self.gateway.open and not self.gateway.beginning)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.fleet.close()
        self.gateway.line.channel.close()
        for _, _, files in self.said:
            for file in files:
                os.close(file)


@pytest.fixture
def router(writers) -> Iterator[Router]:
    router = Router(writers.addresses)
    yield router
    router.stop()


def read_all(client: socket.socket) -> bytes:
    reply = b""
    while data := client.recv(65_536):
        reply += data
    return reply


def records_of(file: int) -> list[tuple[bytes, bytes]]:
    journal = Journal(os.dup(file))
    records = [*journal.records()]
    journal.close()
    return records


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("expect", [(), ("Expect: 100-continue",)], ids=["plain", "asks first"])
def test_a_router_may_die_at_every_moment(writers, router, stream, expect):
    asked = request({"prompt": "a", "max_tokens": 4, "stream": stream}, *expect)
    client, ours = pair()
    journal = shared_memory()
    with client, ours:
        client.sendall(asked)
        router.take(ours, journal)
        reply = read_all(client)
    records = wait_for(lambda: (r := records_of(journal)) and r[-1][0] == ENDED and r)
    os.close(journal)
    assert [kind for kind, _ in records].count(ADMITTED) == 1
    worker = reply.partition(b"X-Flux-Worker: ")[2].partition(b"\r\n")[0]

    def answer_after(done: int, sent: int, took: bool) -> bytes:
        """If a router died after `done` records, when `sent` bytes had gone."""
        client, ours = pair()
        file = shared_memory()
        with client, ours:
            client.sendall(asked)
            old = Journal(os.dup(file))
            for record in records[:done]:
                old.add(*record)
            old.close()
            if took:
                ours.recv(len(asked), socket.MSG_WAITALL)
            ours.sendall(reply[:sent])
            router.take(ours, file)
            got = read_all(client)
        os.close(file)
        return got

    def anyone(reply: bytes) -> bytes:
        """Another worker may write an answer that had not begun."""
        for address in writers.addresses:
            reply = reply.replace(address.encode(), worker)
        return reply

    moments, before, now = 0, 0, 0
    for done in range(len(records)):  # after the last one, the client knows that it is over
        if done:
            kind, data = records[done - 1]
            size = len(data) - EVENTS.size - EVENTS.unpack_from(data)[1] if kind == WENT else 0
            before, now = now, now + size
        # It had sent all of the last record, none, or a part.
        for sent in {before, (before + now) // 2, max(before, now - 1), now}:
            for took in (False, True) if done and records[done - 1][0] == CAME else (done > 0,):
                assert anyone(answer_after(done, sent, took)) == reply, (done, sent, took)
                moments += 1
    assert moments >= 6
    assert router.gateway.taken_over == moments - 1  # the first had written nothing down


def after(router: Router, records: list[tuple[bytes, bytes]], sent: bytes = b"") -> bytes:
    """What a client gets that had asked and was `sent` something, if the journal says this."""
    client, ours = pair()
    journal = Journal(shared_memory())
    for record in records:
        journal.add(*record)
    with client, ours:
        client.sendall(ASKED)
        ours.recv(len(ASKED), socket.MSG_WAITALL)
        ours.sendall(sent)
        router.take(ours, journal.file)
        reply = read_all(client)
    journal.close()
    return reply


def test_an_answer_with_a_hole_is_never_sent(router, writers):
    """If the numbers do not fit together, the client sees that its answer breaks off."""
    came, sent = [(CAME, ASKED), (ADMITTED, b"")], b"HTTP/1.1 200 OK\r\n\r\n"
    assert after(router, came, sent) == sent  # more than the journal knows
    far = (SO_FAR, Past(total=100, events=1, reports=[b"[0]"], admitted=True).as_json())
    assert after(router, [*came, far], sent) == sent  # less than what it says was sent
    assert not writers.asked


def test_nobody_goes_on_after_the_end(router, writers):
    assert after(router, [(CAME, ASKED), (ADMITTED, b""), (ENDED, b"")]) == b""
    assert not writers.asked


def test_half_a_request_is_not_taken_twice(router):
    client, ours = pair()
    journal = Journal(shared_memory())
    journal.add(CAME, ASKED[:-10])
    with client, ours:
        client.sendall(ASKED[:-10])
        router.take(ours, journal.file)  # the one before died between writing it down and taking it
        time.sleep(0.1)
        client.sendall(ASKED[-10:])
        assert events(read_all(client)) == whole(4)
    journal.close()


def test_who_was_let_in_waits_until_a_server_is_found(router):
    """A new router may not have found one yet. Somebody new would be told so."""
    for i in range(2):
        router.fleet.router.set_up(i, False)
    assert after(router, [(CAME, ASKED)]).startswith(b"HTTP/1.1 503 ")
    found = threading.Timer(0.3, router.fleet.router.set_up, (1, True))
    found.start()
    assert events(after(router, [(CAME, ASKED), (ADMITTED, b"")])) == whole(4)


def test_a_key_is_checked_even_if_a_router_died_before(writers):
    router = Router(writers.addresses, limits=Limits({"secret": "somebody"}))
    asked = request({"prompt": "a", "max_tokens": 2, "stream": True})
    for admitted, status in ((False, b"401"), (True, b"200")):
        client, ours = pair()
        journal = Journal(shared_memory())
        journal.add(CAME, asked)
        if admitted:
            journal.add(ADMITTED)
        with client, ours:
            client.sendall(asked)
            router.take(ours, journal.file)
            assert read_all(client).split()[1] == status
        journal.close()
    router.stop()


def test_the_journal_of_a_long_answer_stays_short(writers, router, monkeypatch):
    monkeypatch.setattr(keeper, "ROOM", 5_000)
    writers.gap, tokens = 0.0005, 1_000
    client, ours = pair()
    journal = shared_memory()
    before = len(os.listdir("/dev/fd"))
    with client, ours:
        client.sendall(request({"prompt": "a", "max_tokens": tokens, "stream": True, "pad": 50}))
        router.take(ours, journal)
        reply = read_all(client)
        assert events(reply) == whole(tokens, 50)
        wait_for(lambda: router.said and router.said[-1][0] == keeper.LET_GO)
        journals = [Journal(files[0]) for kind, _, files in router.said if kind == keeper.REPLACE]
        router.said.clear()
        # Of 60,000 bytes of text and 1,000 reports. The last one is about all of them.
        assert len(journals) >= 2 and max(len(one.memory) for one in journals) < 40_000
        last = journals[-1]
        past = last.read()
        assert past.total == len(reply) > len(past.went) and past.complete and past.admitted
        assert past.reports == [*(b"[%d]" % i for i in range(tokens)), b""]
        for one in journals:
            one.close()
        wait_for(lambda: len(os.listdir("/dev/fd")) <= before)
    os.close(journal)


def test_what_waits_for_a_slow_client_stays_in_the_journal(writers, router, monkeypatch):
    monkeypatch.setattr(keeper, "ROOM", 5_000)
    connections, keep = [], KeptSocket.keep
    monkeypatch.setattr(
        KeptSocket, "keep", lambda self, *args: (connections.append(self), keep(self, *args))
    )
    writers.gap = 0.002  # so that every event is written by itself
    client, ours = pair()
    journal = shared_memory()
    with client, ours:
        client.sendall(request({"prompt": "a", "max_tokens": 300, "stream": True, "pad": 20_000}))
        router.take(ours, journal)
        waiting = 0
        while not waiting or waiting != connections[0].unsent():  # until nothing moves any more
            waiting = connections[0].unsent() if connections else 0
            time.sleep(0.3)
        now = Journal(os.dup(connections[0].journal.file))
        past = now.read()
        assert waiting <= len(past.went) < past.total  # the rest was forgotten when it had gone
        now.close()
        assert events(read_all(client)) == whole(300, 20_000)
    os.close(journal)


# The keeper alone


@pytest.fixture
def alone() -> Iterator[keeper.Keeper]:
    with socket.create_server(("127.0.0.1", 0)) as listening:
        yield keeper.Keeper(None, listening, 1.0)


def test_only_deaths_in_quick_succession_are_suspicious(alone):
    alone.held[0] = held = SimpleNamespace(deaths=0, close=lambda: None)
    for _ in range(10):
        alone.suspect(soon=False)
    for _ in range(keeper.MOST_DEATHS - 1):
        alone.suspect(soon=True)
    assert alone.held == {0: held}
    alone.suspect(soon=True)
    assert not alone.held


def test_it_notices_a_dead_router_that_it_has_something_to_tell(alone):
    client, ours = pair()
    alone.held[0] = Held(ours, shared_memory())
    (mine, its), (wake, waker) = socket.socketpair(), socket.socketpair()
    its.close()
    with client, mine, wake, waker, ThreadPoolExecutor(1) as pool:
        looking = pool.submit(alone.look_after, mine, wake)
        try:
            assert looking.result(5) is None
        finally:
            mine.close()  # which ends it in any case
    assert [*alone.to_send] == [0]  # and the next router is given the same
    alone.held[0].close()


def test_without_files_it_accepts_nobody_until_somebody_leaves(alone, monkeypatch):
    def connect() -> socket.socket:
        client = socket.create_connection(alone.address, timeout=5)
        wait_for(lambda: select.select([alone.listening], [], [], 0)[0])
        alone.accept()
        return client

    with connect():
        assert [*alone.held] == [*alone.to_send] == [0] and not alone.full

        def no_more() -> int:
            raise OSError(errno.EMFILE, "too many open files")

        monkeypatch.setattr(keeper, "shared_memory", no_more)
        with connect() as refused:
            assert refused.recv(1) == b""
        assert alone.full and [*alone.held] == [0]
        alone.heard(keeper.LET_GO, 0, [])
        assert not alone.full and not alone.held


# Real processes


class Kept:
    """`python -m flux.router --keep`, and its parts."""

    def __init__(self, addresses: list[str], *options: str, code: str = "") -> None:
        with socket.create_server(("127.0.0.1", 0)) as probe:
            self.address = probe.getsockname()
        command = [sys.executable, *(["-c", code] if code else ["-m", "flux.router"])]
        command += ["--keep", "--port", str(self.address[1]), "--workers", *addresses, *options]
        path = os.pathsep.join([SOURCE, os.environ.get("PYTHONPATH", "")])
        self.keeper = subprocess.Popen(
            command, env=os.environ | {"PYTHONPATH": path}, stderr=subprocess.PIPE, text=True
        )
        self.said: list[str] = []
        threading.Thread(target=lambda: self.said.extend(self.keeper.stderr), daemon=True).start()
        wait_for(self.healthy, 60)

    def healthy(self) -> bool:
        with contextlib.suppress(OSError):
            return b" 200 " in self.ask(b"GET /health HTTP/1.1\r\n\r\n")[:20]
        return False

    def connect(self) -> socket.socket:
        return socket.create_connection(self.address, timeout=30)

    def ask(self, asked: bytes) -> bytes:
        with self.connect() as client:
            client.sendall(asked)
            return read_all(client)

    def router(self) -> int | None:
        found = subprocess.run(
            ["pgrep", "-P", str(self.keeper.pid)], capture_output=True, text=True
        )
        return int(found.stdout) if found.stdout.strip() else None

    def kill_router(self, sign: int = signal.SIGKILL) -> int:
        old = wait_for(self.router)
        os.kill(old, sign)
        return wait_for(lambda: (new := self.router()) != old and new)

    def stop(self) -> None:
        router = self.router()
        self.keeper.kill()
        if router:
            with contextlib.suppress(ProcessLookupError):
                os.kill(router, signal.SIGKILL)
        self.keeper.wait()


@pytest.fixture
def start(writers) -> Iterator:
    started = []

    def start(*options: str, **more: str) -> Kept:
        started.append(Kept(writers.addresses, *options, **more))
        return started[-1]

    yield start
    for kept in started:
        kept.stop()


def files_of(process: int) -> int:
    if os.path.isdir(f"/proc/{process}/fd"):
        return len(os.listdir(f"/proc/{process}/fd"))
    command = ["lsof", "-a", "-p", str(process), "-d", "0-99999"]  # and no libraries
    listed = subprocess.run(command, capture_output=True, text=True)
    return len(listed.stdout.splitlines())


def test_no_client_notices_that_routers_are_killed(writers, start):
    writers.gap = 0.01
    kept = start()
    before, router_before = files_of(kept.keeper.pid), files_of(wait_for(kept.router))
    # Of every four, one is not streamed, and one has so much text that its journal is replaced.
    bodies = [
        {"prompt": str(i), "max_tokens": 200 + i, "stream": i % 4 != 3, "pad": 2000 * (i % 4 == 2)}
        for i in range(40)
    ]
    with ThreadPoolExecutor(60) as pool:
        replies = [pool.submit(kept.ask, request(body)) for body in bodies]
        late = []
        for _ in range(keeper.MOST_DEATHS):  # one more so quickly would look like their fault
            time.sleep(0.4)
            os.kill(wait_for(kept.router), signal.SIGTERM)  # which it leaves to its keeper
            os.kill(wait_for(kept.router), signal.SIGKILL)
            # New clients come while there is none.
            late += [pool.submit(kept.ask, request(bodies[0] | {"max_tokens": 5}))]
        for body, reply in zip(bodies, replies, strict=True):
            if body["stream"]:
                assert events(reply.result()) == whole(body["max_tokens"], body["pad"])
            else:
                assert json.loads(events(reply.result())[0]) == {"text": "a" * body["max_tokens"]}
        for reply in late:
            assert events(reply.result()) == whole(5)
    assert any(body.get("answer_so_far") for body in writers.asked)
    metrics = kept.ask(b"GET /metrics HTTP/1.1\r\n\r\n").decode()
    assert f"\nflux_router_deaths_total {keeper.MOST_DEATHS}\n" in metrics
    # And nothing is left behind in either of them.
    wait_for(lambda: files_of(kept.keeper.pid) <= before)
    wait_for(lambda: files_of(kept.router()) <= router_before)


def test_a_request_that_was_half_sent_goes_on(start):
    kept = start()
    asked = request({"prompt": "a", "max_tokens": 3, "stream": True})
    with kept.connect() as client:
        for i in range(0, len(asked), 40):
            client.sendall(asked[i : i + 40])
            time.sleep(0.05)
            if i in (40, 80):
                kept.kill_router()
        assert events(read_all(client)) == whole(3)


def test_a_client_that_does_not_keep_up(start):
    """Its answer waits in the router, in the system and in the journal when the router dies."""
    kept = start()
    with kept.connect() as client:
        client.sendall(request({"prompt": "a", "max_tokens": 300, "stream": True, "pad": 20_000}))
        time.sleep(1)
        kept.kill_router()
        assert events(read_all(client)) == whole(300, 20_000)


def test_large_requests_and_answers(writers, start):
    writers.gap = 1e-6
    kept = start()
    body = {"prompt": "a" * 3_000_000, "max_tokens": 1_000_000}
    with ThreadPoolExecutor(1) as pool:
        reply = pool.submit(kept.ask, request(body))
        wait_for(lambda: writers.asked)
        kept.kill_router()
        assert json.loads(events(reply.result())[0]) == {"text": "a" * 1_000_000}
    assert all(asked["prompt"] == body["prompt"] for asked in writers.asked)
    assert len(writers.asked) == 2


def test_a_client_that_leaves_while_there_is_no_router(writers, start):
    writers.gap = 0.02
    kept = start()
    before = files_of(kept.keeper.pid)
    with kept.connect() as client:
        client.sendall(request({"prompt": "a", "max_tokens": 500, "stream": True}))
        client.recv(100)
        os.kill(wait_for(kept.router), signal.SIGKILL)
    wait_for(kept.healthy)
    wait_for(lambda: files_of(kept.keeper.pid) <= before)


def test_the_last_answers_end_after_sigterm_even_if_the_router_dies(writers, start):
    writers.gap = 0.01
    kept = start()
    with ThreadPoolExecutor(5) as pool:
        asked = request({"prompt": "a", "max_tokens": 150, "stream": True})
        replies = [pool.submit(kept.ask, asked) for _ in range(5)]
        wait_for(lambda: len(writers.asked) == 5)
        os.kill(wait_for(kept.router), signal.SIGINT)  # as Ctrl-C does
        kept.keeper.terminate()
        time.sleep(0.2)
        with pytest.raises(ConnectionRefusedError):
            kept.connect()
        kept.kill_router()
        assert all(events(reply.result()) == whole(150) for reply in replies)
    assert kept.keeper.wait(10) == 0


def test_without_its_keeper_a_router_finishes_and_makes_room(writers, start):
    writers.gap = 0.01
    kept = start()
    router = wait_for(kept.router)
    with ThreadPoolExecutor(5) as pool:
        asked = request({"prompt": "a", "max_tokens": 150, "stream": True})
        replies = [pool.submit(kept.ask, asked) for _ in range(5)]
        wait_for(lambda: len(writers.asked) == 5)
        kept.keeper.kill()
        kept.keeper.wait()
        assert all(events(reply.result()) == whole(150) for reply in replies)

    def gone() -> bool:
        try:
            os.kill(router, 0)
        except ProcessLookupError:
            return True
        return False

    wait_for(gone)
    with socket.create_server(kept.address):
        pass


POISON = """
import os
from flux import keeper, router

class Fragile(keeper.KeptGateway):
    async def answer(self, writer, method, path, raw, answer):
        if b"poison" in raw:
            os._exit(3)
        await super().answer(writer, method, path, raw, answer)

keeper.KeptGateway = Fragile
router.main()
"""


def test_a_request_that_kills_routers_does_not_do_so_forever(start):
    kept = start(code=POISON)
    started = time.time()
    assert kept.ask(request({"prompt": "poison", "max_tokens": 3, "stream": True})) == b""
    assert time.time() - started < 15
    good = request({"prompt": "a", "max_tokens": 3, "stream": True})
    assert events(kept.ask(good)) == whole(3)
    assert sum("ended with code 3" in line for line in kept.said) == keeper.MOST_DEATHS + 1


def test_a_router_that_cannot_start_ends_its_keeper(writers):
    code = """
import sys
from flux import keeper, router

class Broken(keeper.KeptGateway):
    def __init__(self, *args, **options):
        raise RuntimeError("broken")

keeper.KeptGateway = Broken
router.main()
"""
    command = [sys.executable, "-c", code, "--keep", "--port", "0", "--workers", *writers.addresses]
    env = os.environ | {"PYTHONPATH": os.pathsep.join([SOURCE, os.environ.get("PYTHONPATH", "")])}
    ended = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert ended.returncode == 1 and "broken" in ended.stderr
