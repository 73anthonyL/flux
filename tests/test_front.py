"""The public side of the demo, visited by people who do not mean well."""

import asyncio
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from flux.front import Front
from flux.limits import Limits
from flux.score import COUNTS, day_of

SECRET = {"Modal-Key": "wk-1", "Modal-Secret": "ws-2"}
QUESTION = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 9, "temperature": 0}
JSON = {"Content-Type": "application/json"}


class Gpu:
    """Stands in for the machine that costs money. Whatever it has seen would have woken it."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, bytes]] = []
        self.proceed, self.left = threading.Event(), threading.Event()
        self.slow, self.chunked = 0.0, True
        gpu = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self, status: int, *pieces: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Modal-Function-Call-Id", "fc-1")  # with which Modal refuses it
                if gpu.chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for i, piece in enumerate(pieces):
                        if i:
                            gpu.proceed.wait(10)
                        chunk = b"%x\r\n%s\r\n" % (len(piece), piece)
                        self.wfile.write(chunk if gpu.chunked else piece)
                    if gpu.chunked:
                        self.wfile.write(b"0\r\n\r\n")
                    self.close_connection = True
                except OSError:
                    gpu.left.set()

            def take(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                gpu.seen.append((self.command, self.path, body))
                if any(self.headers[name] != value for name, value in SECRET.items()):
                    return self.answer(401, b"{}")
                if self.path == "/state":
                    time.sleep(gpu.slow)
                    return self.answer(200, b'{"servers": [{"up": true}]}')
                many = 2000 if b"long" in body else 1
                self.answer(200, b"data: 1\n\n", *[b"data: 2\n\n" * many] * many)

            do_GET = do_POST = take

            def log_message(self, *args: object) -> None:
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.address = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def stop(self) -> None:
        self.proceed.set()
        self.http.shutdown()
        self.http.server_close()


class Visit:
    """A door that is open to visitors."""

    def __init__(self, folder, servers: str, **options: object) -> None:
        options = {"hours": 1, "secret": SECRET, "limits": Limits(most_tokens=400)} | options
        self.front, self.loop = Front(folder, servers, **options), asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        listening = self.front.listen("127.0.0.1", 0)
        self.server = asyncio.run_coroutine_threadsafe(listening, self.loop).result(10)
        self.port = self.server.sockets[0].getsockname()[1]

    def open(self, path: str, body: object = None, headers: dict = JSON, method: str = ""):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        raw = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        connection.request(method or ("GET" if raw is None else "POST"), path, raw, headers)
        return connection, connection.getresponse()

    def ask(self, *what: object, **options: object) -> tuple[int, str]:
        connection, response = self.open(*what, **options)
        try:
            return response.status, response.read().decode()
        finally:
            connection.close()

    def stop(self) -> None:
        async def end() -> None:
            self.server.close()
            for task in self.front.open:
                task.cancel()
            await asyncio.gather(*self.front.open, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(end(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)


@pytest.fixture
def gpu():
    gpu = Gpu()
    yield gpu
    gpu.stop()


@pytest.fixture
def visit(gpu, tmp_path):
    visits = []

    def make(servers: str = "", **options: object) -> Visit:
        visits.append(Visit(tmp_path, servers or gpu.address, **options))
        return visits[-1]

    yield make
    for one in visits:
        one.stop()


def ran_for(folder, hours: float) -> None:
    part = {"since": "2026-12-28", "pauses": [], "days": {day_of(time.time()): 3600 * hours}}
    (folder / "gpu.json").write_text(json.dumps(part | dict.fromkeys(COUNTS, 0) | {"kills": 3}))


def test_looking_at_the_page_does_not_wake_the_gpu(visit, gpu, tmp_path):
    ran_for(tmp_path, 0.5)
    door = visit()
    status, page = door.ask("/")
    assert status == 200 and "<title>flux" in page
    about = json.loads(door.ask("/about")[1])
    assert about["door"] and about["score"]["open"] and about["score"]["kills"] == 3
    if about["recording"]:
        assert json.loads(door.ask("/recording")[1])["race"]
    state = json.loads(door.ask("/state")[1])
    assert state["asleep"] and state["servers"] == [] and state["score"]["open"]
    for path in ("/health", "/metrics", "/v1/models", "/kill/0", "/start", "/../score.py", "//"):
        assert door.ask(path)[0] == 404, path
    for path in ("/v1/completions", "/kill/2", "/kill/0/", "/kill/", "/state", "/", "/metrics"):
        assert door.ask(path, {})[0] == 404, path
    assert door.ask("/", method="DELETE")[0] == 405
    assert not gpu.seen


def test_a_button_wakes_it_for_some_minutes(visit, gpu, monkeypatch):
    door = visit()
    assert door.ask("/start", {}) == (200, "{}") and not gpu.seen
    assert json.loads(door.ask("/state")[1]) == {"servers": [{"up": True}]}
    assert gpu.seen == [("GET", "/state", b"")]
    monkeypatch.setattr(Front, "AWAKE", 0.0)
    assert json.loads(door.ask("/state")[1])["asleep"] and len(gpu.seen) == 1
    monkeypatch.setattr(Front, "AWAKE", 60.0)
    door.front.pressed = -float("inf")
    gpu.proceed.set()
    assert door.ask("/kill/1", {"x": 1})[0] == 200  # every button counts, not only the first
    assert gpu.seen[-1] == ("POST", "/kill/1", b"{}")
    door.front.latest = (0.0, b"")
    assert "servers" in json.loads(door.ask("/state")[1]) and gpu.seen[-1][1] == "/state"


def test_nothing_gets_through_once_the_time_is_used_up(visit, gpu, tmp_path, monkeypatch):
    door = visit()
    assert door.ask("/start", {})[0] == 200  # somebody is still there
    ran_for(tmp_path, 1.01)
    monkeypatch.setattr(Front, "FRESH", 0.0)
    for path in ("/v1/chat/completions", "/start", "/crowd", "/kill/0"):
        status, text = door.ask(path, QUESTION)
        assert status == 503 and "used up" in text
    for _ in range(3):
        state = json.loads(door.ask("/state")[1])
        assert state["asleep"] and not state["score"]["open"]
    assert not gpu.seen


def test_the_door_shuts_if_nobody_knows_how_long_the_gpu_ran(visit, gpu, monkeypatch, capfd):
    broken = []

    def refresh() -> None:
        if broken:
            raise RuntimeError("volume busy")

    door = visit(refresh=refresh)
    monkeypatch.setattr(Front, "FRESH", 0.0)
    assert door.ask("/start", {})[0] == 200
    broken.append(1)
    assert door.ask("/start", {})[0] == 200  # once is no reason to send everybody away
    monkeypatch.setattr(Front, "STALE", 0.0)
    assert door.ask("/start", {})[0] == 503 and door.ask("/")[0] == 200
    assert not json.loads(door.ask("/about")[1])["score"]["open"]
    assert "volume busy" in capfd.readouterr().err and not gpu.seen


def said(content: object, **more: object) -> dict:
    return QUESTION | {"messages": [{"role": "user", "content": content}]} | more


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"[]",
        b"nonsense",
        b"[" * 10_000,
        {},
        {"prompt": "x"},
        said(""),
        said("x" * 4001),
        said(None),
        said([{"type": "text", "text": "x"}]),
        said("\ud800"),
        QUESTION | {"messages": QUESTION["messages"] * 2},
        QUESTION | {"messages": "x"},
        QUESTION | {"messages": ["x"]},
        QUESTION | {"messages": [{"role": "system", "content": "x"}]},
        said("x", max_tokens=401),
        said("x", max_tokens=0),
        said("x", max_tokens=1e9),
        said("x", max_tokens=True),
        said("x", max_tokens=None),
        said("x", temperature=-1),
        said("x", temperature="1"),
        said("x", temperature=float("nan")),
        said("x", temperature=float("inf")),
    ],
    ids=lambda body: str(body)[:60],
)
def test_nonsense_does_not_reach_the_gpu(visit, gpu, body):
    status, text = visit().ask("/v1/chat/completions", body)
    assert status == 400 and json.loads(text)["error"]["message"] and not gpu.seen


def test_only_what_the_page_needs_comes_through(visit, gpu):
    gpu.proceed.set()
    extra = {"n": 50, "structured_outputs": {"regex": "(a*)*b"}, "max_completion_tokens": 10**6}
    extra |= {"tools": [], "answer_so_far": [1] * 99, "model": "x", "stream": False}
    asked = said("Hi", guess_ahead=False, logprobs=True, ignore_eos=True) | extra
    assert visit().ask("/v1/chat/completions", asked)[0] == 200
    ((method, path, raw),) = gpu.seen
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert json.loads(raw) == QUESTION | {
        **{"guess_ahead": False, "stream": True, "stream_options": {"include_usage": True}}
    }


def test_a_body_that_is_too_long_is_not_kept(visit, gpu):
    status, text = visit().ask("/v1/chat/completions", b" " * 20_000)
    assert status == 400 and "oversized" in text and not gpu.seen


def test_the_answer_comes_piece_by_piece(visit, gpu):
    connection, response = visit().open("/v1/chat/completions", QUESTION)
    assert response.status == 200 and response.read(9) == b"data: 1\n\n"
    gpu.proceed.set()  # and not before the visitor has read the first piece
    assert response.read() == b"data: 2\n\n"
    connection.close()


@pytest.mark.parametrize("chunked", [True, False])
def test_of_the_answer_only_the_text_and_its_type_come_through(visit, gpu, chunked):
    """Modal refuses an answer that has one of its own headers, which the GPU's answers have."""
    gpu.chunked = chunked
    gpu.proceed.set()
    connection, response = visit().open("/v1/chat/completions", QUESTION)
    assert response.status == 200 and response.read() == b"data: 1\n\ndata: 2\n\n"
    names = {name.lower(): value for name, value in response.getheaders()}
    assert names.pop("content-type") == "text/event-stream"
    assert names == {"connection": "close", "cache-control": "no-cache"}
    connection.close()


def test_the_gpu_stops_for_a_visitor_who_has_left(visit, gpu):
    connection, response = visit().open("/v1/chat/completions", said("a long story"))
    assert response.read(9) == b"data: 1\n\n"
    response.close()
    connection.close()
    time.sleep(0.2)
    gpu.proceed.set()
    assert gpu.left.wait(10)


def test_servers_that_are_away(visit, gpu):
    door = visit("http://127.0.0.1:9")  # where nobody listens
    assert door.ask("/start", {})[0] == 200
    for what in (("/state",), ("/v1/chat/completions", QUESTION), ("/kill/0", {})):
        assert door.ask(*what)[0] == 503
    wrong = visit(secret={"Modal-Key": "wk-1", "Modal-Secret": "old"})
    assert wrong.ask("/start", {})[0] == 200 and wrong.ask("/state")[0] == 503


def test_the_state_is_asked_once_for_everybody(visit, gpu, monkeypatch):
    door = visit()
    door.ask("/start", {})
    gpu.slow, answers = 0.2, []
    many = [threading.Thread(target=lambda: answers.append(door.ask("/state"))) for _ in range(20)]
    for one in many:
        one.start()
    for one in many:
        one.join()
    assert [status for status, _ in answers] == [200] * 20 and len(gpu.seen) <= 3


def test_pages_from_somewhere_else_cannot_press_the_buttons(visit, gpu):
    door = visit()
    for kind in ("text/plain", "application/x-www-form-urlencoded", ""):
        assert door.ask("/kill/0", {}, headers={"Content-Type": kind})[0] == 415
    assert door.ask("/start", {}, headers={"Content-Type": "application/json; charset=utf-8"})[0]
    assert "Access-Control-Allow-Origin" not in door.open("/")[1].headers and not gpu.seen


def test_visits_are_counted_without_remembering_who(visit, gpu, tmp_path, monkeypatch):
    monkeypatch.setattr(Front, "FRESH", 0.0)
    limits = Limits(per_minute=1, burst=2, client_header="X-Forwarded-For")
    door = visit(limits=limits)

    def press(address: str) -> int:
        return door.ask("/start", {}, headers=JSON | {"X-Forwarded-For": address})[0]

    # The first address in a header is what the visitor wrote, the last is what the proxy saw.
    assert [press(f"10.0.0.{i}, 192.0.2.1") for i in range(3)] == [200, 200, 429]
    assert press("192.0.2.2") == 200
    assert json.loads(door.ask("/about")[1])["score"]["visits"] == 2
    (file,) = tmp_path.glob("*.json")
    assert json.loads(file.read_text())["visits"] == 2 and "192.0" not in file.read_text()
    assert json.loads(file.read_text())["days"] == {}  # this machine has no GPU
