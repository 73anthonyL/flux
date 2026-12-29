"""The kernel for the tensor cores against exact attention, on prompts of awkward lengths."""

import re
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from emulator import emulate, machine_code, needs_clang, source

from flux.config import QWEN2_5_1_5B
from flux.paged_attention import gather
from flux.prompt_attention import (
    CUDA_SHAPES,
    CopyingAttention,
    TensorCoreAttention,
    best_prompt_attention,
    causal_mask,
)

BLOCK = 16
SMALL = replace(QWEN2_5_1_5B, hidden_size=192, num_heads=6, num_kv_heads=2)  # 3 share one, 32 wide
nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)


class Emulated(TensorCoreAttention):
    def __init__(self, library, config, shape: tuple[int, int]) -> None:
        self.library, self.dim, self.only = library, config.head_dim, shape

    def shape(self, *_) -> tuple[int, int]:
        return self.only

    def stream(self) -> None:
        return None


class Always(TensorCoreAttention):
    def __init__(self, config, shape: tuple[int, int]) -> None:
        super().__init__(config)
        self.only = shape

    def shape(self, *_) -> tuple[int, int]:
        return self.only


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    out = tmp_path_factory.mktemp("emulator")
    return {
        c.head_dim: emulate("prompt_attention", [f"-DDIM={c.head_dim}"], out / f"{c.head_dim}.so")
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


@pytest.mark.parametrize("shape", CUDA_SHAPES, ids=str)
@pytest.mark.parametrize("name", CASES)
def test_the_emulated_kernel_is_exact(libraries, name, shape):
    check(Emulated(libraries[SMALL.head_dim], SMALL, shape), SMALL, name, "cpu")


@pytest.mark.parametrize("name", ["one more than a warp", "tiles and blocks end elsewhere"])
def test_the_emulated_kernel_is_exact_in_the_size_of_qwen(libraries, name):
    check(Emulated(libraries[128], QWEN2_5_1_5B, (32, 8)), QWEN2_5_1_5B, name, "cpu")


@nvidia
@pytest.mark.parametrize("config", [SMALL, QWEN2_5_1_5B], ids=["small", "qwen"])
@pytest.mark.parametrize("shape", CUDA_SHAPES, ids=str)
@pytest.mark.parametrize("name", CASES)
def test_the_kernel_is_exact_on_a_gpu(config, name, shape):
    check(Always(config, shape), config, name, "cuda")


@pytest.mark.parametrize("name", CASES)
def test_copying_is_exact(name):
    check(CopyingAttention(), SMALL, name, "cuda" if torch.cuda.is_available() else "cpu")


def test_blocks_of_another_size(libraries):
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))
    q, keys, values, blocks = case(SMALL, 9, 20, "cpu", block=4)
    actual = kernel(q, keys, values, blocks, 9, 4).float()
    torch.testing.assert_close(actual, exact(q, keys, values, blocks, 9, 4), atol=4e-3, rtol=2e-3)


def test_queries_that_lie_apart(libraries):
    """The queries of a chunk are a part of those of the batch, and may be a view of more."""
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))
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


def test_more_queries_share_a_copy_if_there_are_enough_blocks():
    shape = object.__new__(TensorCoreAttention).shape
    chosen = {n: shape(n, kv_heads=2, sharing=6) for n in (1, 208, 209, 256, 416, 417, 2048)}
    small, medium, large = (16, 4), (16, 8), (32, 8)
    assert chosen == {
        1: small, 208: small, 209: medium, 256: medium, 416: medium, 417: large, 2048: large
    }  # fmt: skip
    assert shape(256, kv_heads=8, sharing=4) == large
    assert (shape(80, kv_heads=8, sharing=4), shape(64, kv_heads=8, sharing=4)) == (medium, small)


def test_the_chosen_shape_is_the_one_that_runs():
    launched = []
    kernel = object.__new__(Emulated)
    kernel.library = SimpleNamespace(launch_attend=lambda *a: launched.append(a[-3:-1]) or 0)
    kernel.dim = SMALL.head_dim
    for kernel.only in CUDA_SHAPES:
        kernel(*case(SMALL, 0, 20, "cpu"), 0, BLOCK)
    assert [tuple(x.value for x in sizes) for sizes in launched] == [*CUDA_SHAPES]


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
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))
    q, keys, values, blocks = case(SMALL, 0, 20, "cpu")
    with pytest.raises(TypeError, match="float16"):
        kernel(q.float(), keys, values, blocks, 0, BLOCK)
    with pytest.raises(TypeError, match="int32"):
        kernel(q, keys, values, blocks.long(), 0, BLOCK)
    with pytest.raises(ValueError, match="another size"):
        kernel(q, keys, values, blocks, 13, BLOCK)
    with pytest.raises(ValueError, match="another size"):
        kernel(q[..., :16], keys, values, blocks, 0, BLOCK)


def stays_in_registers(ptx: str) -> None:
    # 16 groups of channels times those of tokens and queries, for scores and values.
    products = sum(2 * 16 * 4 * rows // 16 for rows, _ in CUDA_SHAPES)
    assert ptx.count("mma.sync.aligned.m16n8k8") == products
    assert not re.search(r"\bst\.local", ptx)
    assert not re.search(r"\bld\.global(\.nc)?\.[a-z]16\b", ptx)
    # A tile has 512 times 16 bytes of keys, and of values. The first is loaded before the loop.
    loads = sum(2 * 2 * 512 // (32 * warps) for _, warps in CUDA_SHAPES)
    assert len(re.findall(r"\bld\.global(\.nc)?\.v4\.[a-z]32\b", ptx)) == loads


@needs_clang
def test_the_kernel_compiles_for_a_t4(tmp_path):
    ptx = machine_code("prompt_attention", ["-DDIM=128"], tmp_path / "k.ptx")
    assert ".target sm_75" in ptx
    stays_in_registers(ptx)


@nvidia
def test_the_compiler_of_nvidia_does_not_spill_either(tmp_path):
    out, flags = tmp_path / "k.ptx", "-O3 -use_fast_math -std=c++17 -arch=sm_75 --ptx -DDIM=128"
    command = ["nvcc", *flags.split(), source("prompt_attention"), "-o", str(out)]
    subprocess.run(command, check=True)
    stays_in_registers(out.read_text())
