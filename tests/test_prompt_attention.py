"""The kernel for the tensor cores against exact attention, on prompts of awkward lengths."""

import re
import shutil
import subprocess
from collections import Counter
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from emulator import emulate, machine_code, needs_clang, source

from flux.config import QWEN2_5_1_5B
from flux.paged_attention import gather
from flux.prompt_attention import (
    CUDA_ROWS,
    CUDA_WARPS,
    CopyingAttention,
    TensorCoreAttention,
    best_prompt_attention,
    causal_mask,
    cuda_defines,
)

BLOCK = 16
SMALL = replace(QWEN2_5_1_5B, hidden_size=192, num_heads=6, num_kv_heads=2)  # 3 share one, 32 wide
VARIANTS = {"rows": 32}, {"tile": 64}, {"prefetch": False}, {"rows": 32, "tile": 64}
nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)


class Emulated(TensorCoreAttention):
    def __init__(self, library, config, warps: int, rows: int = CUDA_ROWS) -> None:
        self.library, self.dim, self.only, self.rows = library, config.head_dim, warps, rows

    def warps(self, *_) -> int:
        return self.only

    def stream(self) -> None:
        return None


class Always(TensorCoreAttention):
    def __init__(self, config, warps: int, **variant) -> None:
        super().__init__(config, **variant)
        self.only = warps

    def warps(self, *_) -> int:
        return self.only


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    out = tmp_path_factory.mktemp("emulator")
    return {
        c.head_dim: emulate("prompt_attention", cuda_defines(c.head_dim), out / f"{c.head_dim}.so")
        for c in (SMALL, QWEN2_5_1_5B)
    }


def case(config, start: int, tokens: int, device: str, spread: float = 1.0, block: int = BLOCK):
    g = torch.Generator().manual_seed(1000 * start + tokens)
    heads = config.num_kv_heads
    needed, num_blocks = -(-(start + tokens) // block), 60
    shape = (num_blocks * block, heads, config.head_dim)
    keys, values = (torch.randn(shape, generator=g) * spread for _ in "kv")
    q = torch.randn((tokens, heads, config.queries_per_kv_head, config.head_dim), generator=g)
    # Whoever reads past the end of the table ends far outside of the memory.
    table = torch.randperm(num_blocks, generator=g)[: needed + 8].int()
    table[needed:] = 2**24
    blocks = table[:needed]
    # What nobody may see is large enough to be noticed.
    last = (start + tokens - 1) % block + 1
    keys[int(blocks[-1]) * block + last : (int(blocks[-1]) + 1) * block] = 90.0
    return *(
        (x * s).half().to(device) for x, s in ((q, spread), (keys, 1), (values, 1))
    ), blocks.to(device)


def exact(q, keys, values, blocks, start: int, block: int = BLOCK) -> torch.Tensor:
    q, keys, values, blocks = (
        q.cpu().float(),
        keys.cpu().float(),
        values.cpu().float(),
        blocks.cpu(),
    )
    k, v = (gather(x, blocks, block)[:, None] for x in (keys, values))
    mask = causal_mask(start, len(q), k.shape[-2], q)
    y = F.scaled_dot_product_attention(q.permute(1, 2, 0, 3), k, v, attn_mask=mask)
    return y.permute(2, 0, 1, 3)


CASES = {  # position of the first token, tokens, how far apart the scores are
    "one token": (0, 1, 1.0),
    "one token behind others": (70, 1, 1.0),
    "two": (31, 2, 1.0),
    "a full warp from the start": (0, 16, 1.0),
    "one more than a warp": (5, 17, 1.0),
    "tiles and blocks end elsewhere": (43, 50, 1.0),
    "one score dominates": (20, 40, 4.0),
}


def check(kernel, config, name: str, device: str) -> None:
    start, tokens, spread = CASES[name]
    q, keys, values, blocks = case(config, start, tokens, device, spread)
    actual = kernel(q, keys, values, blocks, start, BLOCK)
    assert actual.shape == q.shape
    expected = exact(q, keys, values, blocks, start)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=4e-3 * spread, rtol=2e-3)


@pytest.mark.parametrize("warps", CUDA_WARPS)
@pytest.mark.parametrize("name", CASES)
def test_the_emulated_kernel_is_exact(libraries, name, warps):
    check(Emulated(libraries[SMALL.head_dim], SMALL, warps), SMALL, name, "cpu")


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_every_variant_is_exact(variant, tmp_path):
    defines = cuda_defines(SMALL.head_dim, **variant)
    library = emulate("prompt_attention", defines, tmp_path / "k.so")
    kernel = Emulated(library, SMALL, 4, variant.get("rows", CUDA_ROWS))
    for name in CASES:
        check(kernel, SMALL, name, "cpu")


@nvidia
@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_every_variant_is_exact_on_a_gpu(variant):
    for name in CASES:
        for warps in CUDA_WARPS:
            check(Always(QWEN2_5_1_5B, warps, **variant), QWEN2_5_1_5B, name, "cuda")


@pytest.mark.parametrize("name", ["one more than a warp", "tiles and blocks end elsewhere"])
def test_the_emulated_kernel_is_exact_in_the_size_of_qwen(libraries, name):
    check(Emulated(libraries[128], QWEN2_5_1_5B, 4), QWEN2_5_1_5B, name, "cpu")


@nvidia
@pytest.mark.parametrize("config", [SMALL, QWEN2_5_1_5B], ids=["small", "qwen"])
@pytest.mark.parametrize("warps", CUDA_WARPS)
@pytest.mark.parametrize("name", CASES)
def test_the_kernel_is_exact_on_a_gpu(config, name, warps):
    check(Always(config, warps), config, name, "cuda")


@pytest.mark.parametrize("name", CASES)
def test_copying_is_exact(name):
    check(CopyingAttention(), SMALL, name, "cuda" if torch.cuda.is_available() else "cpu")


def test_blocks_of_another_size(libraries):
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, 2)
    q, keys, values, blocks = case(SMALL, 9, 20, "cpu", block=4)
    actual = kernel(q, keys, values, blocks, 9, 4).float()
    torch.testing.assert_close(actual, exact(q, keys, values, blocks, 9, 4), atol=4e-3, rtol=2e-3)


def test_queries_that_lie_apart(libraries):
    """The queries of a chunk are a part of those of the batch, and may be a view of more."""
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, 2)
    q, *rest = case(SMALL, 3, 18, "cpu")
    apart = torch.stack((q, -q), dim=1)[:, 0]
    assert not apart.is_contiguous()
    assert kernel(apart, *rest, 3, BLOCK).equal(kernel(q, *rest, 3, BLOCK))


def test_the_latest_mask_is_not_used_for_another_prompt():
    copying = CopyingAttention()
    for start, tokens in ((0, 20), (0, 20), (4, 20), (4, 16), (0, 20), (0, 19)):
        q, keys, values, blocks = case(SMALL, start, tokens, "cpu")
        actual = copying(q, keys, values, blocks, start, BLOCK).float()
        expected = exact(q, keys, values, blocks, start)
        torch.testing.assert_close(actual, expected, atol=4e-3, rtol=2e-3)


def test_more_warps_share_a_block_if_there_are_enough_blocks():
    kernel = object.__new__(TensorCoreAttention)
    kernel.target_blocks, kernel.rows = 80, 16
    chosen = {n: kernel.warps(n, kv_heads=2, sharing=6) for n in (1, 256, 432, 512, 2048)}
    assert chosen == {1: 2, 256: 2, 432: 4, 512: 4, 2048: 8}
    kernel.rows = 32
    assert kernel.warps(512, kv_heads=2, sharing=6) == 2


def test_only_gpus_with_tensor_cores_get_the_kernel(monkeypatch):
    monkeypatch.setattr("flux.prompt_attention.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("flux.prompt_attention.build", lambda *args: None)
    capability = [(7, 5)]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability[0])
    cpu, cuda = torch.device("cpu"), torch.device("cuda")

    def chosen(device=cuda, dtype=torch.float16, config=QWEN2_5_1_5B):
        return type(best_prompt_attention(config, device, dtype))

    assert chosen() is TensorCoreAttention
    assert chosen(device=cpu) is chosen(dtype=torch.float32) is CopyingAttention
    assert chosen(config=replace(QWEN2_5_1_5B, own_head_dim=12)) is CopyingAttention
    capability[0] = (7, 0)
    assert chosen() is CopyingAttention


def test_what_the_kernel_would_misread_is_refused(libraries):
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, 1)
    q, keys, values, blocks = case(SMALL, 0, 20, "cpu")
    with pytest.raises(TypeError, match="float16"):
        kernel(q.float(), keys, values, blocks, 0, BLOCK)
    with pytest.raises(TypeError, match="int32"):
        kernel(q, keys, values, blocks.long(), 0, BLOCK)
    with pytest.raises(ValueError, match="another size"):
        kernel(q, keys, values, blocks, 13, BLOCK)
    with pytest.raises(ValueError, match="another size"):
        kernel(q[..., :16], keys, values, blocks, 0, BLOCK)


def stays_in_registers(ptx: str, **variant) -> None:
    # 16 groups of channels times those of tokens and queries, for scores and values.
    products = 2 * 16 * (variant.get("tile", 32) // 8) * (variant.get("rows", 16) // 16)
    assert ptx.count("mma.sync.aligned.m16n8k8") == products * len(CUDA_WARPS)
    assert not re.search(r"\bst\.local", ptx)
    assert not re.search(r"\bld\.global(\.nc)?\.[a-z]16\b", ptx)
    # 16 bytes at a time: keys, and values of two tokens, for blocks of 256, 128 and 64 threads.
    loads = sum(-(-variant.get("tile", 32) * 16 // n) * 2 for n in (256, 128, 64))
    loads *= 2 if variant.get("prefetch", True) else 1  # before the first tile and in the loop
    assert len(re.findall(r"\bld\.global(\.nc)?\.v4\.[a-z]32\b", ptx)) >= loads


@needs_clang
@pytest.mark.parametrize("variant", ({}, *VARIANTS), ids=str)
def test_the_kernel_compiles_for_a_t4(variant, tmp_path):
    ptx = machine_code("prompt_attention", cuda_defines(128, **variant), tmp_path / "k.ptx")
    assert ".target sm_75" in ptx
    stays_in_registers(ptx, **variant)


@nvidia
def test_the_compiler_of_nvidia_does_not_spill_either(tmp_path):
    out, flags = tmp_path / "k.ptx", ["-O3", "-use_fast_math", "-std=c++17", "-arch=sm_75", "--ptx"]
    command = ["nvcc", *flags, *cuda_defines(128), source("prompt_attention"), "-o", str(out)]
    subprocess.run(command, check=True)
    ptx = out.read_text()
    print(Counter(re.findall(r"\b((?:ld|st)\.(?:global|shared|local)[.\w]*)", ptx)))
    stays_in_registers(ptx)
