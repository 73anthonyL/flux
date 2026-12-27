"""Every attention kernel against the portable version, on histories of awkward lengths."""

import re
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch
from emulator import emulate, machine_code, needs_clang

from flux.config import QWEN2_5_1_5B
from flux.paged_attention import CudaAttention, GatherAttention, MetalAttention, cuda_defines

HERE = Path(__file__).parent
BLOCK = 16
SMALL = replace(QWEN2_5_1_5B, hidden_size=256, num_heads=8, num_kv_heads=4)  # 2 queries, 32 wide
SHAPES = {"qwen2.5-1.5b": QWEN2_5_1_5B, "small": SMALL}

needs_metal = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")


def case(config, lengths: list[int], device: str, spread: float = 1.0):
    g = torch.Generator().manual_seed(sum(lengths))
    num_blocks, width = 160, -(-max(lengths) // BLOCK)

    def pool():
        shape = (num_blocks * BLOCK, config.num_kv_heads, config.head_dim)
        return (torch.randn(shape, generator=g) * spread).half().to(device)

    q = torch.randn(
        (len(lengths), config.num_kv_heads, config.queries_per_kv_head, config.head_dim),
        generator=g,
    )
    blocks = torch.stack([torch.randperm(num_blocks, generator=g)[:width] for _ in lengths])
    for row, n in zip(blocks, lengths, strict=True):
        row[-(-n // BLOCK) :] = 0  # the scheduler pads short tables with block 0
    return (
        (q * spread).half().to(device),
        pool(),
        pool(),
        blocks.int().to(device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
    )


def reference(args) -> torch.Tensor:
    q, keys, values, blocks, lengths = (a.cpu() for a in args)
    return GatherAttention(BLOCK)(q.float(), keys.float(), values.float(), blocks, lengths)


CASES = {
    "one token": ([1], 1.0),
    "chunk edges": ([32, 33, 128, 129], 1.0),
    "very different lengths": ([1, 260, 17], 1.0),
    "one score dominates": ([90, 45], 4.0),
}


def check(kernel, config, name: str, device: str) -> None:
    lengths, spread = CASES[name]
    args = case(config, lengths, device, spread)
    actual = kernel(*args).cpu().float()
    torch.testing.assert_close(actual, reference(args), atol=4e-3 * spread, rtol=2e-3)


@needs_metal
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_metal_kernel_matches_reference(shape, name):
    check(MetalAttention(SHAPES[shape], BLOCK), SHAPES[shape], name, "mps")


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)
@pytest.mark.parametrize("target_blocks", [1, 640])  # never split, and split when possible
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_cuda_kernel_matches_reference(shape, name, target_blocks):
    kernel = CudaAttention(SHAPES[shape], BLOCK, target_blocks=target_blocks)
    check(kernel, SHAPES[shape], name, "cuda")


@pytest.fixture(scope="module")
def emulated(tmp_path_factory):
    """The CUDA kernel compiled for the CPU, one library per shape."""
    out = tmp_path_factory.mktemp("emulator")
    return {
        shape: emulate("paged_attention", cuda_defines(config, BLOCK), out / f"{shape}.so")
        for shape, config in SHAPES.items()
    }


@pytest.mark.parametrize("splits", [1, 3, 7])  # with 7, some splits have no tokens at all
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_emulated_cuda_kernel_matches_reference(emulated, shape, name, splits):
    kernel = partial(CudaAttention.call, emulated[shape], splits=splits, stream=None)
    check(kernel, SHAPES[shape], name, "cpu")


@needs_clang
def test_cuda_kernel_compiles_for_a_t4(tmp_path):
    ptx = machine_code("paged_attention", cuda_defines(QWEN2_5_1_5B, BLOCK), tmp_path / "k.ptx")
    assert ".target sm_75" in ptx
    # Spilling the accumulators to memory would undo the point of keeping them in registers.
    assert "st.local" not in ptx
    # Loading float16 values one at a time would make load instructions the bottleneck.
    assert re.search(r"ld\.global(\.nc)?\.v[24]\.", ptx)
    assert not re.search(r"ld\.global(\.nc)?\.[a-z]16\b", ptx)
