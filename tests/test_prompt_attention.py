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
    MOST_CHUNKS,
    CopyingAttention,
    PromptChunk,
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
        self._chunks = None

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


def case(config, parts, device: str = "cpu", spread: float = 1.0, block: int = BLOCK):
    """Queries, keys and values, and a chunk for each part (position of its first token, tokens)."""
    g = torch.Generator().manual_seed(sum(1000 * start + tokens for start, tokens in parts))
    heads, sharing = config.num_kv_heads, config.queries_per_kv_head
    needed = [-(-(start + tokens) // block) for start, tokens in parts]
    num_blocks = sum(needed) + 9
    shape = (num_blocks * block, heads, config.head_dim)
    keys, values = (torch.randn(shape, generator=g) * s for s in (spread, 1))
    q = torch.randn((sum(n for _, n in parts), heads, sharing, config.head_dim), generator=g)
    # Whoever reads past the end of a table ends far outside of the memory.
    tables = torch.randperm(num_blocks, generator=g).int().split([*needed, 9])
    row, chunks = 7, []  # behind some tokens that are not in chunks
    for (start, tokens), blocks in zip(parts, tables[:-1], strict=True):
        table = F.pad(blocks, (0, 8), value=2**24).to(device)
        chunks.append(PromptChunk(row, row + tokens, table[: len(blocks)], start))
        row += tokens
        # What nobody may see is large enough to be noticed.
        last = (start + tokens - 1) % block + 1
        keys[int(blocks[-1]) * block + last : (int(blocks[-1]) + 1) * block] = 90.0
    return *(x.half().to(device) for x in (q * spread, keys, values)), chunks


def exact(q, keys, values, chunks, block: int = BLOCK) -> torch.Tensor:
    out, (q, keys, values) = [], (x.cpu().float() for x in (q, keys, values))
    for c in chunks:
        k, v = (gather(x, c.blocks.cpu(), block)[:, None] for x in (keys, values))
        rows = q[c.begin - chunks[0].begin : c.end - chunks[0].begin]
        mask = causal_mask(c.start, len(rows), k.shape[-2], rows)
        y = F.scaled_dot_product_attention(rows.permute(1, 2, 0, 3), k, v, attn_mask=mask)
        out.append(y.permute(2, 0, 1, 3))
    return torch.cat(out)


CASES = {  # for each chunk the position of its first token and its tokens; the spread of the scores
    "one token": ([(0, 1)], 1.0),
    "one token behind others": ([(70, 1)], 1.0),
    "two": ([(31, 2)], 1.0),
    "a full warp from the start": ([(0, 16)], 1.0),
    "one more than a warp": ([(5, 17)], 1.0),
    "tiles and blocks end elsewhere": ([(43, 50)], 1.0),
    "one score dominates": ([(20, 40)], 4.0),
    "the end of one prompt and the start of another": ([(90, 6), (0, 43)], 1.0),
    "five prompts": ([(0, 1), (3, 33), (64, 16), (0, 20), (17, 2)], 1.0),
}


def check(kernel, config, name: str, device: str) -> None:
    parts, spread = CASES[name]
    q, keys, values, chunks = case(config, parts, device, spread)
    actual = kernel(q, keys, values, chunks, BLOCK)
    assert actual.shape == q.shape
    expected = exact(q, keys, values, chunks)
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
    given = case(SMALL, [(9, 20), (2, 5)], block=4)
    actual = kernel(*given, 4).float()
    torch.testing.assert_close(actual, exact(*given, 4), atol=4e-3, rtol=2e-3)


def test_queries_that_lie_apart(libraries):
    """The queries of the chunks are a part of those of the batch, and may be a view of more."""
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))
    q, *rest = case(SMALL, [(3, 18)])
    apart = torch.stack((q, -q), dim=1)[:, 0]
    assert not apart.is_contiguous()
    assert kernel(apart, *rest, BLOCK).equal(kernel(q, *rest, BLOCK))


def test_more_chunks_than_fit_into_one_launch(libraries):
    kernel = Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))
    given = case(SMALL, [(n % 5, 1 + n % 3) for n in range(MOST_CHUNKS + 3)])
    assert len(kernel.launches(given[-1], BLOCK, 2, 3)) == 2
    torch.testing.assert_close(kernel(*given, BLOCK).float(), exact(*given), atol=4e-3, rtol=2e-3)


def test_nothing_is_kept_for_the_chunks_of_another_step(libraries):
    for attention in (CopyingAttention(), Emulated(libraries[SMALL.head_dim], SMALL, (16, 4))):
        for start, tokens in ((0, 20), (0, 20), (4, 20), (4, 16), (0, 20), (0, 19)):
            given = case(SMALL, [(start, tokens)])
            for _ in range(2):  # layers
                actual = attention(*given, BLOCK).float()
                torch.testing.assert_close(actual, exact(*given), atol=4e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "sizes, fastest",  # tokens, and how many come before them
    [
        ([(1, 3584)], (16, 4)),
        ([(128, 1536)], (16, 4)),
        ([(256, 1536)], (16, 8)),
        ([(512, 0)], (16, 8)),  # 2% from the fastest
        ([(512, 3584)], (32, 8)),
        ([(384, 1664), (128, 0)], (16, 8)),
        ([(64, 1024)] * 4, (16, 8)),
        ([(128, 2048)] * 4, (32, 8)),
        ([(32, 512)] * 16, (32, 8)),
    ],
    ids=str,
)
def test_the_shape_is_the_fastest_on_a_t4(sizes, fastest):
    """In results/t4_run11/joined.json, with 2 KV heads that serve 6 queries each."""
    assert object.__new__(TensorCoreAttention).shape(sizes, 2, 6) == fastest


def test_more_heads_are_more_work_to_share():
    shape = object.__new__(TensorCoreAttention).shape
    assert (shape([(128, 512)], 2, 6), shape([(128, 512)], 8, 6)) == ((16, 4), (32, 8))


def test_the_chosen_shape_is_the_one_that_runs():
    launched = []
    kernel = object.__new__(Emulated)
    kernel.library = SimpleNamespace(launch_attend=lambda *a: launched.append(a[-3:-1]) or 0)
    kernel.dim = SMALL.head_dim
    for kernel.only in CUDA_SHAPES:
        kernel._chunks = None
        kernel(*case(SMALL, [(0, 20)]), BLOCK)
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
    q, keys, values, (chunk,) = case(SMALL, [(0, 20)])
    with pytest.raises(TypeError, match="float16"):
        kernel(q.float(), keys, values, [chunk], BLOCK)
    with pytest.raises(TypeError, match="int32"):
        kernel(q, keys, values, [replace(chunk, blocks=chunk.blocks.long())], BLOCK)
    with pytest.raises(ValueError, match="more tokens than its blocks"):
        kernel(q, keys, values, [replace(chunk, start=13)], BLOCK)
    for other in (q[..., :16], q[:19]):
        with pytest.raises(ValueError, match="another size"):
            kernel(other, keys, values, [chunk], BLOCK)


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
