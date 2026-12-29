"""The score of the demo, and the page that is there while the GPU is not."""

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


def test_the_machine_without_a_gpu_counts_no_time(tmp_path):
    clock = Clock()
    page = Score(tmp_path, clock=clock, gpu=False)
    page.add("visits")
    clock.now += 3600
    page.save(page.written())
    found = Score(tmp_path, hours=1, clock=clock).total()
    assert found["visits"] == 1 and found["hours_today"] == 0 and found["open"]
