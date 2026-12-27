"""The score of the demo, and the page that is there while the GPU is not."""

import json
from wsgiref.util import setup_testing_defaults

from flux.front import Front
from flux.score import Score, total

NOON = 1_798_372_800.0  # 2026-12-27 12:00 UTC


class Clock:
    def __init__(self, now: float = NOON) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_demos_that_overlap_do_not_lose_counts(tmp_path):
    clock = Clock()
    old, new = Score(tmp_path, clock=clock), Score(tmp_path, clock=clock)
    for score, kills in ((old, 2), (new, 3)):
        for _ in range(kills):
            score.add("kills")
        score.mine["pauses"].append(float(kills))
    new.save(new.written())
    old.save(old.written())  # the older one is the last to write
    assert len([*tmp_path.iterdir()]) == 2
    later = Score(tmp_path, clock=clock)
    later.add("kills")
    found = later.total()
    assert found["kills"] == 6 and found["lost"] == 0
    assert found["pause_median"] == 2.5 and found["pause_longest"] == 3.0
    later.save(later.written())
    later.save(later.written())  # replaces its own file, or it would count twice
    assert Score(tmp_path, clock=clock).total()["kills"] == 6


def test_a_file_that_nobody_can_read_does_not_break_the_page(tmp_path):
    score = Score(tmp_path)
    score.add("answers")
    score.save(score.written())
    (tmp_path / "broken.json").write_text('{"kills": 1')
    assert Score(tmp_path).total()["answers"] == 1


def test_nothing_is_written_without_a_folder():
    score = Score()
    score.add("kills")
    score.save(score.written())
    assert score.total()["kills"] == 1 and score.total()["open"]


def test_the_time_of_a_day_runs_out_and_comes_back(tmp_path):
    clock = Clock()
    first = Score(tmp_path, hours=2, clock=clock)
    clock.now += 3600
    assert first.total()["hours_today"] == 1 and first.total()["open"]
    first.save(first.written())
    clock.now += 600  # switched off, which costs nothing
    second = Score(tmp_path, hours=2, clock=clock)
    clock.now += 3599
    assert second.total()["open"]
    clock.now += 1
    assert not second.total()["open"]
    assert second.total()["since"] == "2026-12-27"
    clock.now += 11 * 3600  # the next day in UTC
    assert Score(tmp_path, hours=2, clock=clock).total()["open"]


def test_a_day_that_has_not_begun_yet():
    empty = total([], hours=1, now=NOON)
    assert empty["open"] and empty["kills"] == 0 and empty["pause_median"] is None
    assert empty["since"] == "2026-12-27"


def ask(front: Front, path: str, method: str = "GET") -> tuple[str, dict, bytes]:
    environ, said = {}, []
    setup_testing_defaults(environ)
    environ |= {"PATH_INFO": path, "REQUEST_METHOD": method}
    data = b"".join(front(environ, lambda status, headers: said.extend([status, dict(headers)])))
    return said[0], said[1], data


def test_the_front_page_needs_no_servers(tmp_path, monkeypatch):
    monkeypatch.setattr("flux.front.RECORDING", tmp_path / "recording.json")
    score, refreshed = Score(tmp_path / "score"), []
    front = Front(tmp_path / "score", "https://gpu.example/", 2, lambda: refreshed.append(1))
    status, headers, data = ask(front, "/")
    assert status == "200 OK" and b"<title>flux" in data and "text/html" in headers["Content-Type"]
    assert not refreshed  # only the score needs it
    about = json.loads(ask(front, "/about")[2])
    assert about["live"] == "https://gpu.example" and not about["recording"]
    assert about["score"]["kills"] == 0 and about["score"]["open"]
    assert ask(front, "/recording")[0].startswith("404")
    assert ask(front, "/", "POST")[0].startswith("404")
    assert ask(front, "/kill/0")[0].startswith("404")

    score.add("kills")
    score.save(score.written())
    (tmp_path / "recording.json").write_text("{}")
    assert json.loads(ask(front, "/about")[2])["score"]["kills"] == 0  # read a moment ago
    assert len(refreshed) == 1
    monkeypatch.setattr(Front, "FRESH", 0.0)
    about = json.loads(ask(front, "/about")[2])
    assert about["score"]["kills"] == 1 and about["recording"] and len(refreshed) == 2
    status, headers, data = ask(front, "/recording", "HEAD")
    assert status == "200 OK" and headers["Content-Length"] == "2" and data == b""
