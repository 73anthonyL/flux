"""Sorting what a GPU did in some steps, with a recording made by hand."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from trace_steps import kind, sort_out  # noqa: E402


def work(name: str, start: float, length: float, category: str = "kernel") -> dict:
    return {"cat": category, "name": name, "ts": start, "dur": length}


def test_time_and_launches_are_given_per_step():
    events = [
        {"name": "process_name", "ph": "M"},
        work("aten::mm", 0, 90, "cpu_op"),  # not on the GPU
        work("void gemm_kernel<float>(int)", 1000, 4000),
        work("void gemm_kernel<float>(int)", 5000, 2000),
        work("Memcpy HtoD", 7500, 500, "gpu_memcpy"),
        work("scan_history(int, int)", 7800, 1200),  # overlaps the one before, which is no gap
        work("silu", 10_000, 1000),
    ]
    found = sort_out(list(reversed(events)), steps=2)
    assert found["kinds"]["products"] == pytest.approx({"launches": 1, "ms": 3.0})
    assert found["kinds"]["attention"] == pytest.approx({"launches": 0.5, "ms": 0.6})
    assert found["kinds"]["between"] == pytest.approx({"launches": 1, "ms": 0.75})
    assert next(iter(found["names"])) == "void gemm_kernel<float>(int)"
    assert found["idle_ms"] == pytest.approx((0.5 + 1.0) / 2)
    assert found["span_ms"] == pytest.approx(10.0 / 2)
    assert sort_out([work("aten::mm", 0, 90, "cpu_op")], steps=2) == {}


@pytest.mark.parametrize(
    "name, expected",
    [
        ("void gemvNSP_kernel<short, float>", "products"),
        ("merge_splits(Partial const*, __half*, int)", "attention"),
        ("void at::native::mem_eff_attention::attention_kernel<...>", "attention"),
        ("flashinfer::BatchDecodeWithPagedKVCacheKernel", "attention"),
        ("void attend<Shape<32, 8> >(__half const*, __half const*)", "attention"),
        ("triton_poi_fused_mul_silu_0", "between"),
        ("rotate_and_store(__half const*)", "between"),
        ("gated(__half const*)", "between"),
        ("Memcpy HtoD (Pageable -> Device)", "between"),
    ],
)
def test_kernels_are_known_by_their_names(name, expected):
    assert kind(name) == expected
