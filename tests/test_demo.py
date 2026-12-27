"""The page on which visitors kill servers, with real processes."""

import asyncio
import http.client
import json
import signal
import sys
import time
from dataclasses import replace

import pytest

pytest.importorskip("tokenizers")
from test_fleet import ask, free_port, start, wait_for  # noqa: E402
from test_model import TINY, hf_model  # noqa: E402
from test_routing import FakeWorker, Front  # noqa: E402
from test_server import VOCAB, write_snapshot  # noqa: E402

from flux.demo import Demo, Team  # noqa: E402
from flux.limits import Limits, Refused  # noqa: E402
from flux.router import Answer  # noqa: E402
from flux.score import COUNTS, Score  # noqa: E402

SLEEPER = """
import signal, sys, time
def leave(*_):
    open(sys.argv[1], "a").write("left in peace ")
    sys.exit()
signal.signal(signal.SIGTERM, leave)
open(sys.argv[1], "a").write("began ")
time.sleep(60)
"""


def test_the_team_starts_the_dead_again_and_ends_everybody(tmp_path):
    notes = [tmp_path / "0", tmp_path / "1"]

    def read(i: int) -> str:
        return notes[i].read_text() if notes[i].exists() else ""

    team = Team([[sys.executable, "-c", SLEEPER, str(note)] for note in notes], pause=0.1)
    try:
        wait_for(lambda: read(0) and read(1))
        others = team.processes[0]
        team.kill(1)
        wait_for(lambda: read(1) == "began began ")
        assert team.processes[0] is others and others.poll() is None and team.starts == [1, 2]
    finally:
        began = time.monotonic()
        team.close()
    assert time.monotonic() - began < 5 and not team.thread.is_alive()
    assert read(0) == "began left in peace " and read(1) == "began began left in peace "


class Fakes:
    """A fleet and a team without any servers."""

    def __init__(self, *up: bool) -> None:
        self.addresses = [f"127.0.0.1:{free_port()}" for _ in up]
        self.up, self.starts, self.killed = [*up], [1] * len(up), []

    def state(self) -> list[dict]:
        return [{"address": a, "up": u} for a, u in zip(self.addresses, self.up, strict=True)]

    def kill(self, i: int) -> None:
        self.killed.append(i)


def test_one_server_always_stays(monkeypatch):
    fakes = Fakes(True, True, True)
    demo = Demo(fakes, fakes)

    def kill(which: str) -> int:
        try:
            demo.kill(which)
        except Refused as refused:
            return refused.status
        return 200

    assert kill("1") == 200 and fakes.killed == [1]
    assert kill("2") == 429  # not so soon after the last one
    monkeypatch.setattr(Demo, "REST", 0.0)
    fakes.up = [True, False, False]
    assert kill("0") == 409  # the last one
    fakes.up = [True, False, True]
    assert kill("1") == 409  # it is dead already
    assert [kill(which) for which in ("3", "-1", "x", "")] == [404] * 4
    assert kill("2") == 200 and fakes.killed == [1, 2]


def test_the_page_hears_of_servers_that_are_down():
    fakes = Fakes(True, False)
    state = json.loads(asyncio.run(Demo(fakes, fakes).state()))
    assert [server["now"] for server in state["servers"]] == [None, None]
    assert [server["up"] for server in state["servers"]] == [True, False]


def test_the_other_readers_come_only_once_at_a_time(monkeypatch):
    async def visit() -> None:
        fakes, finish = Fakes(True, True), asyncio.Event()
        asked = []

        async def route(nobody: object, method: str, path: str, raw: bytes) -> None:
            asked.append(json.loads(raw)["messages"][-1]["content"])
            await finish.wait()

        demo = Demo(fakes, fakes)
        monkeypatch.setattr(demo, "route", route)
        demo.gather()
        with pytest.raises(Refused, match="still here"):
            demo.gather()
        await asyncio.sleep(0)
        assert len({*asked}) == len(asked) == 16
        finish.set()
        await asyncio.gather(*demo.crowd)
        await asyncio.sleep(0)
        assert not demo.crowd
        demo.gather()  # and now they may come again
        await asyncio.gather(*demo.crowd)
        assert len(asked) == 32

    asyncio.run(visit())


@pytest.fixture
def workers():
    workers = [FakeWorker() for _ in range(2)]
    yield workers
    for worker in workers:
        worker.proceed.set()
        worker.stop()


@pytest.fixture
def front(workers):
    def gateway(fleet, **options) -> Demo:
        return Demo(fleet, Fakes(True, True), **options)

    front = Front([worker.address for worker in workers], gateway, check_every=1000)
    yield front
    front.stop()


STREAM = {"prompt": "x", "stream": True}


def counts(front: Front) -> dict:
    return {k: v for k, v in front.gateway.score.mine.items() if k in COUNTS and v}


@pytest.mark.parametrize(
    ("moods", "expected", "pauses"),
    [
        (("writes", "writes"), {"answers": 1}, 0),
        (("dies", "writes"), {"answers": 1, "rescued": 1}, 1),
        (("dies at the end", "writes"), {"answers": 1, "rescued": 1}, 1),
        (("dies first", "writes"), {"answers": 1}, 0),  # the reader had nothing yet
        (("dies", "dies"), {"lost": 1}, 0),
        (("dies, no tokens", "writes"), {"lost": 1}, 0),
        (("fails", "fails"), {}, 0),  # no answer began
        (("fine", "fine"), {}, 0),  # and one in one piece cannot be cut off
    ],
)
def test_the_score_says_what_became_of_answers(front, workers, moods, expected, pauses):
    for worker, mood in zip(workers, moods, strict=True):
        worker.mood = mood
    front.ask(STREAM)
    assert counts(front) == expected
    assert len(front.gateway.score.mine["pauses"]) == pauses


def test_the_pause_is_what_the_reader_waits(front, workers):
    workers[0].mood, workers[1].mood = "dies", "slow"
    connection, response = front.open(STREAM)
    wait_for(lambda: workers[1].seen)
    time.sleep(0.3)
    workers[1].mood = "writes"  # but this request is lost with the second worker too
    workers[1].proceed.set()
    response.read()
    connection.close()
    assert counts(front) == {"lost": 1}

    answer = Answer()
    for now in (1.0, 2.0):
        answer.reached(now)
    answer.cut = True
    answer.reached(4.5)
    answer.reached(4.6)
    assert answer.pauses == [2.5]


def test_a_reader_who_leaves_later_got_what_they_wanted(front, workers):
    workers[0].mood, workers[1].mood = "dies early", "freezes"
    connection, response = front.open(STREAM)
    while "w2" not in response.readline().decode():
        pass  # the second one has gone on, and is not done
    response.close()
    connection.close()
    wait_for(lambda: counts(front) == {"rescued": 1})
    assert len(front.gateway.score.mine["pauses"]) == 1


def test_a_reader_who_leaves_during_the_pause_is_counted(front, workers):
    workers[0].mood, workers[1].mood = "dies", "slow"
    connection, response = front.open(STREAM)
    wait_for(lambda: workers[1].seen)
    response.close()
    connection.close()
    wait_for(lambda: counts(front) == {"left": 1})


def test_the_page_may_come_from_another_address(front, workers):
    workers[0].mood = workers[1].mood = "writes"
    for what in ((STREAM,), ({"prompt": "x"},), ({}, "/state", "GET"), ({"x": 1}, "/kill/9")):
        connection, response = front.open(*what)
        assert response.headers["Access-Control-Allow-Origin"] == "*", what
        response.read()
        connection.close()


def test_nothing_starts_once_the_time_is_used_up(front, workers):
    front.gateway.score = Score(hours=0)
    for path in ("/v1/completions", "/v1/chat/completions", "/kill/0", "/crowd"):
        status, text, _ = front.ask(STREAM, path)
        assert status == 503 and "used up" in text
    assert not any(worker.seen for worker in workers) and not front.gateway.team.killed
    assert not json.loads(front.ask({}, "/state", "GET")[1])["score"]["open"]
    about = json.loads(front.ask({}, "/about", "GET")[1])
    assert about["live"] == "" and not about["score"]["open"]


def test_the_buttons_count_as_requests_too(front, workers):
    front.gateway.limits = Limits(per_minute=1, burst=2)
    asked = [front.ask({"x": 1}, "/kill/9")[0] for _ in range(3)]
    assert asked == [404, 404, 429]
    assert front.ask({"x": 1}, "/crowd")[0] == 429 and not front.gateway.crowd


def test_an_answer_survives_a_visitor_who_kills_its_server(tmp_path):
    hf_model(replace(TINY, vocab_size=VOCAB)).save_pretrained(tmp_path)
    write_snapshot(tmp_path)
    port = free_port()
    options = ["--model", str(tmp_path), "--device", "cpu", "--kv-gb", "0.05"]
    options += ["--score", str(tmp_path / "score")]
    demo = start("flux.demo", port, "--servers", "2", "--most-tokens", "3000", *options)

    def servers() -> list[dict]:
        try:
            return json.loads(ask(port, "/state")[1])["servers"]
        except OSError:
            return []

    def sent() -> int:
        lines = ask(port, "/metrics")[1].splitlines()
        return sum(int(x.split()[-1]) for x in lines if x.startswith("flux_router_sent_total{"))

    try:
        wait_for(lambda: servers() and all(s["up"] and s["now"] for s in servers()))
        assert "<title>flux" in ask(port, "/")[1]
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        body = {"prompt": "x", "max_tokens": 2000, "ignore_eos": True, "seed": 1, "temperature": 1}
        connection.request("POST", "/v1/completions", json.dumps(body | {"stream": True}))
        response = connection.getresponse()
        lines = [response.readline().decode() for _ in range(20)]
        assert lines[0].startswith(": worker 127.0.0.1:")
        first = lines[0].split()[-1]
        writing = [s["address"] for s in servers()].index(first)
        assert ask(port, f"/kill/{writing}", {"x": 1})[0] == 200
        assert ask(port, f"/kill/{1 - writing}", {"x": 1})[0] in (409, 429)  # one has to stay
        assert ask(port, "/kill/2", {"x": 1})[0] == 404

        rest = response.read().decode()
        workers = [line.split()[-1] for line in rest.split("\n") if line.startswith(": worker")]
        assert workers == [servers()[1 - writing]["address"]]
        assert rest.endswith("data: [DONE]\n\n")
        events = [
            json.loads(line[6:])["choices"][0]["text"]
            for line in ("".join(lines) + rest).split("\n")
            if line.startswith("data: {")
        ]
        alone = json.loads(ask(port, "/v1/completions", body)[1])
        assert "".join(events) == alone["choices"][0]["text"]

        wait_for(lambda: all(s["up"] for s in servers()))  # it was started again
        assert servers()[writing]["starts"] == 2
        before = sent()
        assert ask(port, "/crowd", {"x": 1})[0] == 200
        wait_for(lambda: sent() == before + 16)
        # One of the visitor and sixteen of the crowd. The state may be a moment old.
        wait_for(lambda: json.loads(ask(port, "/about")[1])["score"]["answers"] == 17)
        wait_for(lambda: json.loads(ask(port, "/state")[1])["crowd"] == 0)
        assert ask(port, "/v1/completions", {"prompt": "x", "max_tokens": 3001})[0] == 400
        demo.send_signal(signal.SIGTERM)
        assert demo.wait(30) == 0
        score = Score(tmp_path / "score").total()  # it was written down
        assert score["kills"] == score["rescued"] == 1 and score["lost"] == score["left"] == 0
        assert score["answers"] == 17 and 0 < score["pause_longest"] < 30
    finally:
        if demo.poll() is None:
            demo.send_signal(signal.SIGTERM)  # so that it ends its servers too
            demo.wait(30)
