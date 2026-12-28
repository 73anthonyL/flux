"""The fused kernels against PyTorch's separate operations, which they replace bit for bit."""

import re
import shutil
from dataclasses import replace

import pytest
import torch
from emulator import emulate, machine_code, needs_clang

from flux.config import QWEN2_5_1_5B
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model, rope, rope_speeds
from flux.passes import Fused, Separate, best_passes, fits
from flux.scheduler import Chunk, Request

nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)
SMALL = replace(
    QWEN2_5_1_5B,
    vocab_size=60,
    hidden_size=128,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    intermediate_size=88,
)


class Emulated(Fused):
    def __init__(self, library, rounds: int) -> None:
        self.library, self.rounds = library, rounds

    def stream(self) -> None:
        return None


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return emulate("passes", ["-DGROUPS=2"], tmp_path_factory.mktemp("emulator") / "passes.so")


@pytest.fixture(params=["emulated 1", "emulated 3", pytest.param("cuda", marks=nvidia)])
def fused(request, library):
    if request.param == "cuda":
        return Fused(), "cuda"
    return Emulated(library, rounds=int(request.param[-1])), "cpu"


def rounded(x: torch.Tensor) -> torch.Tensor:
    return x.half().float()


def rotated_exactly(x, cos, sin):
    """`rotate` with float32 between its operations and every result rounded, as on a GPU. How a CPU
    rounds in between depends on the version of PyTorch."""
    x, cos, sin = x.float(), cos.float(), sin.float()
    return (rounded(x * cos) + x.roll(x.shape[-1] // 2, dims=-1) * sin).half()


def heads_and_angles(tokens: int, query_heads: int, kv_heads: int, dim: int, device: str):
    g = torch.Generator().manual_seed(tokens)
    heads = torch.randn((tokens, query_heads + 2 * kv_heads, dim), generator=g) * 8
    config = replace(SMALL, hidden_size=dim * query_heads, num_heads=query_heads)
    speeds = rope_speeds(config, torch.device(device))
    positions = torch.randint(0, 5000, (tokens,), generator=g).to(device)
    slots = torch.randperm(4 * tokens, generator=g)[:tokens].to(device)
    return heads.half().to(device), *rope(speeds, positions, torch.float16), slots


@pytest.mark.parametrize("norm", [False, True], ids=["one tensor", "queries and keys apart"])
@pytest.mark.parametrize("shape", [(1, 12, 2, 128), (5, 12, 2, 128), (9, 4, 4, 32), (3, 2, 1, 16)])
def test_rotated_and_stored_as_by_separate_operations(fused, shape, norm):
    passes, device = fused
    tokens, query_heads, kv_heads, dim = shape
    heads, cos, sin, slots = heads_and_angles(*shape, device)
    qk, v = heads[:, :-kv_heads], heads[:, -kv_heads:]
    if norm:
        qk = qk.contiguous()  # the norm of Qwen3 returns a tensor of its own
    pool = [torch.full((4 * tokens, kv_heads, dim), 7.0).half().to(device) for _ in "kv"]
    expected = [p.clone() for p in pool]
    q = passes.rotate_and_store(qk, v, cos, sin, slots, *pool)

    turned = rotated_exactly(qk, cos, sin)
    expected[0][slots], expected[1][slots] = turned[:, query_heads:], v
    assert q.equal(turned[:, :query_heads])
    assert pool[0].equal(expected[0])
    assert pool[1].equal(expected[1])
    if device == "cuda":
        again = [torch.full_like(p, 7.0) for p in pool]
        assert q.equal(Separate().rotate_and_store(qk, v, cos, sin, slots, *again))
        assert pool[0].equal(again[0]) and pool[1].equal(again[1])


def every_gate(device: str) -> torch.Tensor:
    """All 65,536 numbers in float16, among them the infinite ones and those that are none."""
    return torch.arange(-(2**15), 2**15, dtype=torch.int32).short().view(torch.half).to(device)


def test_every_possible_gate(fused):
    passes, device = fused
    gate = every_gate(device).view(16, -1)
    for seed in range(1 if device == "cpu" else 20):
        up = torch.randn(gate.shape, generator=torch.Generator().manual_seed(seed)).half()
        both = torch.cat((gate, up.to(device)), dim=1)
        actual, expected = passes.gated(both), Separate().gated(both)
        same = (actual == expected) | (actual.isnan() & expected.isnan())
        if device == "cuda":
            assert same.all(), f"{(~same).sum()} of {same.numel()} differ"
        else:  # the exp() of a CPU may differ in its last bit
            assert (~same).sum() < 10
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=1e-7, equal_nan=True)


@pytest.mark.parametrize("tokens", [1, 2, 7])
@pytest.mark.parametrize("width", [8, 88, 8960])
def test_every_token_gets_its_own_gates(fused, tokens, width):
    passes, device = fused
    g = torch.Generator().manual_seed(width)
    both = (torch.randn((tokens, 2 * width), generator=g) * 4).half().to(device)
    torch.testing.assert_close(passes.gated(both), Separate().gated(both), rtol=2e-3, atol=1e-7)


def small_model(device: str) -> Model:
    g = torch.Generator().manual_seed(0)
    c, layers = SMALL, {}
    for i in range(c.num_layers):
        p, kv = f"model.layers.{i}.", c.num_kv_heads * c.head_dim
        for name, rows, columns in (
            ("self_attn.q_proj", c.hidden_size, c.hidden_size),
            ("self_attn.k_proj", kv, c.hidden_size),
            ("self_attn.v_proj", kv, c.hidden_size),
            ("self_attn.o_proj", c.hidden_size, c.hidden_size),
            ("mlp.gate_proj", c.intermediate_size, c.hidden_size),
            ("mlp.up_proj", c.intermediate_size, c.hidden_size),
            ("mlp.down_proj", c.hidden_size, c.intermediate_size),
        ):
            layers[p + name + ".weight"] = torch.randn((rows, columns), generator=g) * 0.1
            if name[-6:] in ("q_proj", "k_proj", "v_proj"):
                layers[p + name + ".bias"] = torch.randn(rows, generator=g) * 0.1
        layers[p + "input_layernorm.weight"] = torch.ones(c.hidden_size)
        layers[p + "post_attention_layernorm.weight"] = torch.ones(c.hidden_size)
    layers["model.norm.weight"] = torch.ones(c.hidden_size)
    layers["model.embed_tokens.weight"] = torch.randn((c.vocab_size, c.hidden_size), generator=g)
    return Model(c, {name: w.half().to(device) for name, w in layers.items()})


def test_a_model_computes_the_same_with_either(fused):
    """Two requests that write and a prompt of 21 tokens behind 10 others, twice in a row, so that
    the second step reads what the first has stored."""
    passes, device = fused
    model = small_model(device)
    results = []
    for chosen in (Separate(), passes):
        model.passes = chosen
        executor = TorchExecutor(model, 64, 16)
        cache = KVCache(64, 16, prefix_caching=False)
        logits = []
        requests = [Request(i, [(7 * i + 3 * t) % 60 for t in range(33)], 1) for i in range(3)]
        for r in requests:
            cache.admit(r.id, r.tokens)
            cache.grow(r.id, 33)
        for spans in ([(0, 10), (0, 12), (0, 10)], [(10, 1), (12, 1), (10, 21)]):
            plan = [Chunk(r, start, n) for r, (start, n) in zip(requests, spans, strict=True)]
            batch = replace(executor.build(plan, cache), sample=None)
            logits.append(model.forward(batch, executor.pool, executor.decode_attention))
        results.append([*logits, executor.pool.all])
    for actual, expected in zip(results[1], results[0], strict=True):
        assert expected.abs().max() > 0.1
        if device == "cuda":
            assert actual.equal(expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_what_does_not_fit_stays_with_pytorch(monkeypatch):
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    monkeypatch.setattr("flux.passes.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("flux.passes.build", lambda *args, **options: None)
    assert fits(QWEN2_5_1_5B, torch.float16)
    assert not fits(QWEN2_5_1_5B, torch.bfloat16)
    assert not fits(replace(QWEN2_5_1_5B, own_head_dim=24), torch.float16)
    assert not fits(replace(QWEN2_5_1_5B, intermediate_size=8964), torch.float16)
    assert isinstance(best_passes(QWEN2_5_1_5B, cuda, torch.float16), Fused)
    assert isinstance(best_passes(QWEN2_5_1_5B, cpu, torch.float16), Separate)
    assert isinstance(best_passes(QWEN2_5_1_5B, cuda, torch.float32), Separate)


def test_tensors_that_the_kernels_would_misread_are_refused(library):
    passes = Emulated(library, 1)
    heads, cos, sin, slots = heads_and_angles(2, 4, 2, 32, "cpu")
    pool = [torch.zeros((8, 2, 32)).half() for _ in "kv"]
    qk, v = heads[:, :6], heads[:, 6:]
    with pytest.raises(ValueError, match="follow each other"):
        passes.rotate_and_store(qk[..., ::2], v[..., ::2], cos, sin, slots, *pool)
    with pytest.raises(TypeError, match="float16"):
        passes.rotate_and_store(qk, v, cos.float(), sin, slots, *pool)
    with pytest.raises(TypeError, match="int64"):
        passes.rotate_and_store(qk, v, cos, sin, slots.int(), *pool)
    with pytest.raises(TypeError, match="float16"):
        passes.gated(torch.zeros(1, 16))


@needs_clang
def test_the_kernels_compile_for_a_t4(tmp_path):
    ptx = machine_code("passes", ["-DGROUPS=4"], tmp_path / "k.ptx")
    assert ".target sm_75" in ptx
    assert "st.local" not in ptx
    assert re.search(r"ld\.global(\.nc)?\.v[24]\.", ptx)
    assert not re.search(r"(ld|st)\.global(\.nc)?\.[a-z]16\b", ptx)  # one number at a time
