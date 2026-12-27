"""With invariant products, a token gets the same bits in any batch."""

import random
from dataclasses import replace
from functools import partial

import pytest
import torch
from emulator import emulate
from test_model import TINY, hf_model
from test_paged_attention import BLOCK, SHAPES, case, needs_metal

import flux.executor
from flux import invariant, paged_attention
from flux.engine import Engine
from flux.executor import TorchExecutor, choose, choose_invariantly
from flux.invariant import MOST, STEP, Invariant, least_rows
from flux.kv_cache import KVCache, MainMemory
from flux.model import Qwen2
from flux.paged_attention import (
    CudaAttention,
    MetalAttention,
    OneByOne,
    best_attention,
    cuda_defines,
)
from flux.quantized import quantize
from flux.scheduler import Request, SchedulerConfig

LINEAR = torch.nn.functional.linear
LENGTHS = [1, 33, 260, 17, 128, 90, 200]


def library(change_at: int | None, called: list[int]):
    """Like a real one, it adds in another order for small batches, or for every size."""

    def linear(x, weight, bias=None):
        n = len(x)
        called.append(n)
        turn = n % 7 if change_at is None else int(n < change_at)
        order = torch.arange(x.shape[1]).roll(turn).flip(0) if turn else torch.arange(x.shape[1])
        y = torch.zeros(n, len(weight))
        for i in order.tolist():
            y += x[:, i : i + 1] * weight[:, i]
        return y if bias is None else y + bias

    return linear


@pytest.mark.parametrize(("change_at", "least"), [(1, STEP), (33, 40), (40, 40), (None, MOST)])
def test_batches_are_filled_until_the_product_is_steady(monkeypatch, change_at, least):
    called = []
    monkeypatch.setattr(invariant.F, "linear", library(change_at, called))
    weight, bias = torch.randn(5, 12), torch.randn(5)
    assert least_rows(weight, bias) == least
    product, x = Invariant(), torch.randn(700, 12)
    whole = product(x, weight, bias)
    assert whole.shape == (700, 5)
    torch.testing.assert_close(whole, LINEAR(x, weight, bias))
    tried = set(called)
    called.clear()
    for begin, end in ((0, 1), (3, 10), (0, 39), (100, 141), (5, 600), (512, 700)):
        assert product(x[begin:end], weight, bias).equal(whole[begin:end])
    assert set(called) <= tried and min(called) >= least  # nothing that was not checked


def test_a_library_that_cannot_be_steady_is_refused(monkeypatch):
    """If the place of a row matters, no number of rows helps."""

    def linear(x, weight, bias=None):
        return LINEAR(x, weight, bias) * (1 + (torch.arange(len(x)) % 8 == 0)[:, None] * 1e-6)

    monkeypatch.setattr(invariant.F, "linear", linear)
    with pytest.raises(RuntimeError, match="place"):
        least_rows(torch.randn(5, 12))


def check_alone(attention, device: str) -> None:
    q, keys, values, blocks, lengths = case(SHAPES["small"], LENGTHS, device)
    together = attention(q, keys, values, blocks, lengths)
    for i, n in enumerate(LENGTHS):
        own = blocks[i : i + 1, : -(-n // BLOCK)]
        assert attention(q[i : i + 1], keys, values, own, lengths[i : i + 1]).equal(
            together[i : i + 1]
        )


@needs_metal
def test_the_metal_kernel_is_invariant():
    check_alone(MetalAttention(SHAPES["small"], BLOCK), "mps")


def test_the_cuda_kernel_is_invariant_with_a_fixed_number_of_parts(tmp_path):
    kernel = emulate("paged_attention", cuda_defines(SHAPES["small"], BLOCK), tmp_path / "k.so")
    check_alone(partial(CudaAttention.call, kernel, splits=8, stream=None), "cpu")


def test_each_device_gets_an_invariant_attention(monkeypatch):
    monkeypatch.setattr(paged_attention, "build", lambda *_: None)
    monkeypatch.setattr(paged_attention.shutil, "which", lambda _: "nvcc")
    where = SHAPES["small"], BLOCK, torch.device("cuda"), torch.float16
    splits = {
        best_attention(*where, True).splits(n, 2, long) for n in (1, 512) for long in (16, 4096)
    }
    assert splits == {8}
    assert best_attention(*where).splits(1, 2, 4096) != best_attention(*where).splits(512, 2, 4096)

    widths = []

    def attention(q, keys, values, blocks, lengths):
        widths.append((len(q), blocks.shape[1], lengths.tolist()))
        return q

    portable = best_attention(SHAPES["small"], BLOCK, torch.device("cpu"), torch.float32, True)
    portable.attention = attention
    args = case(SHAPES["small"], [1, 33, 16], "cpu")
    assert portable(*args).equal(args[0])
    assert widths == [(1, 1, [1]), (1, 3, [33]), (1, 1, [16])]


@pytest.fixture(params=["cpu", "mps", "cuda"])
def model(request):
    available = {"cpu": True, "mps": torch.backends.mps.is_available()}
    if not available.get(request.param, torch.cuda.is_available()):
        pytest.skip(f"needs {request.param}")
    config = replace(TINY, hidden_size=128, num_heads=4, vocab_size=300, intermediate_size=700)
    dtype = torch.float32 if request.param == "cpu" else torch.float16
    weights = {k: v.to(request.param, dtype) for k, v in hf_model(config).state_dict().items()}
    return Qwen2(config, weights)


def logits_of(model, requests, monkeypatch, blocks: int = 200, slots: int = 0, **settings) -> dict:
    """For each request and position, the numbers that its next token was chosen from."""
    seen = {}

    def spy(logits, requests, positions=None):
        assert len(logits) == 32
        for row, request, at in zip(logits.cpu(), requests, positions, strict=True):
            tokens = tuple(request.tokens[:at])
            # Guesses that turned out wrong are not part of the answer.
            known = seen.setdefault((request.id, at), {})
            known.setdefault(
                tokens if len(tokens) == at else None, row
            )  # rows that fill up come last
        return choose(logits, requests, positions)

    monkeypatch.setattr(flux.executor, "choose", spy)
    executor = TorchExecutor(model, blocks, 4, num_slots=slots)
    assert isinstance(executor.decode_attention, OneByOne) or model.device.type != "cpu"
    cache = KVCache(blocks, 4, main_memory=MainMemory(slots) if slots else None)
    engine = Engine(executor, cache, SchedulerConfig(admission_reserve=0, **settings))
    run = engine.run(requests)
    outputs = {r.id: tuple(r.output) for r in run.requests}
    return seen, outputs, engine.scheduler.preemptions


def requests() -> list[Request]:
    rng = random.Random(0)
    start = [rng.randrange(300) for _ in range(30)]
    return [
        Request(
            i,
            (start[: rng.randrange(30)] + [rng.randrange(300) for _ in range(5)]) * 2,
            20,
            temperature=0.8 if i % 2 else 0.0,
            seed=i,
        )
        for i in range(12)
    ]


def test_every_request_gets_the_bits_that_it_gets_alone(model, monkeypatch):
    model.make_invariant()
    alone, answers = {}, {}
    for request in requests():
        seen, outputs, _ = logits_of(model, [request], monkeypatch)
        alone |= seen
        answers |= outputs
    loads = {
        "all at once": {},
        "small steps": {"max_step_tokens": 24, "max_running": 5},
        "little memory": {"blocks": 45, "slots": 30, "max_running": 8, "max_step_tokens": 40},
        "overlapping": {"overlap": True},
        "guessing": {"draft_tokens": 3},
    }
    for name, load in loads.items():
        seen, outputs, preemptions = logits_of(model, requests(), monkeypatch, **load)
        assert outputs == answers, name
        assert name != "little memory" or preemptions > 0
        compared = 0
        for place, rows in seen.items():
            for tokens, row in rows.items():
                if tokens is not None and tokens in alone.get(place, {}):
                    assert row.equal(alone[place][tokens]), (name, place)
                    compared += 1
        # The newest token is still unknown to the test while steps overlap, and so are guesses.
        assert compared >= {"overlapping": 12, "guessing": 100}.get(name, 12 * 19), name


@pytest.mark.parametrize("count", [1, 32, 33, 80])
def test_tokens_are_drawn_for_a_fixed_number_of_rows(monkeypatch, count):
    logits = torch.randn(count, 50, generator=torch.manual_seed(0))
    requests = [Request(i, [1], 9, temperature=0.7, top_p=0.9, seed=i) for i in range(count)]
    positions = [i % 5 for i in range(count)]
    expected = choose(logits, requests, positions)
    sizes = []

    def spy(logits, requests, positions):
        sizes.append((len(logits), len(requests), len(positions)))
        return choose(logits, requests, positions)

    monkeypatch.setattr(flux.executor, "choose", spy)
    assert choose_invariantly(logits, requests, positions).equal(expected)
    assert set(sizes) == {(32, 32, 32)}


def test_what_cannot_be_invariant_is_refused():
    weights = dict(hf_model(TINY).state_dict())
    whole = Qwen2(TINY, dict(weights))
    whole.make_invariant()
    with pytest.raises(ValueError, match="padded"):
        TorchExecutor(whole, 8, 4, record=lambda work: work)
    wide = replace(TINY, hidden_size=192, intermediate_size=96)
    rounded = {k: quantize(v) if v.ndim == 2 else v for k, v in hf_model(wide).state_dict().items()}
    with pytest.raises(ValueError, match="16 or 32 bits"):
        Qwen2(wide, rounded).make_invariant()
