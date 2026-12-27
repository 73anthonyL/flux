import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from flux.workload import Recorded, read_azure_trace, replay

sys.path.append(str(Path(__file__).parent.parent / "bench"))
from capacity import capacity  # noqa: E402

TRACE = """TIMESTAMP,ContextTokens,GeneratedTokens
2023-11-16 18:15:59.5000000,374,44
2023-11-16 18:16:00.0000009,396,109
2023-11-16 18:16:03.5000000,7,1
"""


def test_reading_a_trace(tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text(TRACE)
    assert read_azure_trace(path) == [
        Recorded(0.0, 374, 44),
        Recorded(0.5, 396, 109),
        Recorded(4.0, 7, 1),
    ]


def test_replay_changes_the_rate_and_nothing_else():
    window = [Recorded(t, n, m) for t, n, m in [(10, 5, 1), (11, 3, 9), (11, 8, 2), (16, 2, 4)]]
    requests = replay(window, rate=2.0, vocab=50, seed=0)
    assert [(len(r.prompt), r.max_new_tokens) for r in requests] == [(5, 1), (3, 9), (8, 2), (2, 4)]
    # Three gaps in 6 s are 0.5 per second, so 2 per second is four times as fast.
    assert [r.arrival for r in requests] == pytest.approx([0, 0.25, 0.25, 1.5])
    assert all(0 <= t < 50 for r in requests for t in r.prompt)


def test_replay_is_repeatable_and_tokens_depend_on_the_seed():
    window = [Recorded(float(t), 20, 5) for t in range(4)]
    prompts = [[r.prompt for r in replay(window, 1.0, 1000, seed)] for seed in (0, 0, 1)]
    assert prompts[0] == prompts[1]
    assert prompts[0] != prompts[2]


def test_capacity_is_where_the_line_crosses_ninety_percent():
    assert capacity([1, 2, 3], [1.0, 0.95, 0.85]) == pytest.approx(2.5)
    assert capacity([1, 2, 3], [1.0, 0.7, 0.95]) == pytest.approx(
        1 + 1 / 3
    )  # the first drop counts
    assert capacity([1, 2], [1.0, 0.9]) is None  # never too slow at these rates
    assert capacity([1, 2], [0.5, 0.1]) is None  # always too slow
    assert np.isclose(capacity([1, 2], [0.9, 0.0]), 1.0)


def test_rounded_arrival_times_are_spread_out():
    from routing import arrival_times

    recorded = [0] * 5 + [3000] * 3 + [6001] * 4 + [8999] * 8  # as in the Mooncake traces
    times = arrival_times(recorded, rate=2.0)
    assert times == arrival_times(recorded, rate=2.0) and times[0] == 0
    assert np.all(np.diff(times) > 0)
    assert times[-1] == pytest.approx(19 / 2.0)
    # At another rate only the scale differs, and every group stays within its own 3 seconds.
    assert np.allclose(np.array(arrival_times(recorded, 1.0)), 2 * np.array(times))
    seconds = np.array(times) / times[-1] * 11.9
    assert seconds[4] < 3 < seconds[8] < 9 < seconds[13]


def test_many_can_fetch_the_same_file_at_once(tmp_path, monkeypatch):
    import fetch

    monkeypatch.setattr(fetch, "CACHE", tmp_path / "cache")
    source = tmp_path / "source"
    source.write_bytes(b"trace" * 500_000)
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()

    def read(_) -> bytes:
        return fetch.fetch(source.as_uri(), "a/b.csv", sha256).read_bytes()

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(read, range(40))) == {source.read_bytes()}
    assert [p.name for p in (tmp_path / "cache/a").iterdir()] == ["b.csv"]
    with pytest.raises(ValueError, match="not the file"):
        fetch.fetch(source.as_uri(), "c.csv", "0" * 64)
    (tmp_path / "cache/a/b.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="not the file"):
        read(0)
