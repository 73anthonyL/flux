"""Taking a recorded step apart, with a recording made by hand."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from prompt_parts import parts_of  # noqa: E402


def event(kind: str, name: str, start: float, length: float, link: int | None = None) -> dict:
    return {"cat": kind, "name": name, "ts": start, "dur": length, "args": {"External id": link}}


def test_gpu_time_goes_to_the_operation_that_launched_it():
    events = [
        {"name": "process_name", "ph": "M"},
        event("cpu_op", "aten::linear", 0, 90, 1),
        event("cpu_op", "aten::addmm", 10, 50, 1),  # inside the one before
        event("cpu_op", "aten::index", 100, 10, 2),
        event("kernel", "gemm(float)", 1000, 4000, 1),
        event("kernel", "gemm(float)", 5000, 1000, 1),
        event("gpu_memcpy", "Memcpy HtoD", 6500, 500, 2),
        event("kernel", "scan_history(int, int)", 6800, 1200, 9),  # launched without PyTorch
        event("kernel", "last", 10_000, 1000, None),
    ]
    found = parts_of(list(reversed(events)))
    assert found["parts_ms"] == pytest.approx(
        {"aten::addmm": 5.0, "scan_history": 1.2, "last": 1.0, "aten::index": 0.5}
    )
    assert next(iter(found["parts_ms"])) == "aten::addmm"
    assert found["idle_ms"] == pytest.approx(0.5 + 2.0)  # two pieces overlap, which is no gap
    assert found["pieces"] == 5
    assert parts_of([event("cpu_op", "aten::linear", 0, 90, 1)]) == {}
