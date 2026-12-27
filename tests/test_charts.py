"""The pictures of the documentation show the published measurements."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import charts  # noqa: E402


@pytest.mark.parametrize("mode", charts.COLORS)
@pytest.mark.parametrize("draw", [charts.attention, charts.adapters])
def test_a_picture_is_what_the_measurements_give(draw, mode):
    name = f"docs/images/{draw.__name__}_{mode}.svg"
    assert (ROOT / name).read_text() == draw(charts.COLORS[mode]), "run bench/charts.py"
