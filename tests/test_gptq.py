"""Rounding that looks at real inputs, and models that were rounded with it."""

import gc
import weakref
from dataclasses import replace

import pytest
import torch
from test_model import LLAMA3, QWEN3, engine, hf_model, prompts
from test_quantized import EVEN, matrix, save

from flux import gptq
from flux.chat import FILES
from flux.gptq import compensate, round_model, text_batch
from flux.model import KVPool, Model
from flux.paged_attention import GatherAttention
from flux.quantized import FourBit, quantize, restore
from flux.scheduler import Request


def related_inputs(count: int, columns: int) -> torch.Tensor:
    """Inputs whose columns are active together, as those of real models are."""
    g = torch.Generator().manual_seed(5)
    causes = torch.randn(count, columns // 4, generator=g)
    noise = torch.randn(count, columns, generator=g)
    return causes @ torch.randn(columns // 4, columns, generator=g) + 0.3 * noise


def test_the_product_is_closer_although_the_weights_are_further_away():
    weight, x = matrix(20, 128), related_inputs(3000, 128)
    seen, unseen = x[:2000], x[2000:]
    near, good = quantize(weight), compensate(weight, seen.T @ seen)

    def error(rounded: FourBit) -> float:
        return ((restore(rounded).float() - weight) @ unseen.T).square().sum().item()

    assert error(good) < 0.3 * error(near)
    assert (restore(good).float() - weight).norm() > (restore(near).float() - weight).norm()


def test_unrelated_inputs_leave_nothing_to_make_up_for():
    weight = matrix(9, 96)
    assert torch.equal(restore(compensate(weight, torch.eye(96))), restore(quantize(weight)))


def test_a_column_that_is_never_active():
    weight, x = matrix(5, 64), related_inputs(500, 64)
    x[:, 7] = 0
    rounded = restore(compensate(weight, x.T @ x)).float()
    assert rounded.isfinite().all()
    assert (rounded - weight).abs().max() < 0.02
    assert restore(compensate(weight, torch.zeros(64, 64))).isfinite().all()


def test_texts_are_read_as_the_model_would_read_them():
    reference = hf_model(EVEN)
    model = Model(EVEN, dict(reference.state_dict()))
    text = torch.tensor(prompts(1, shared=20)[0])
    places = text_batch(len(text), "cpu", torch.float32)
    pool = KVPool(EVEN, len(text), 1, torch.float32, torch.device("cpu"))
    logits = model.forward(replace(places, tokens=text), pool, GatherAttention(1))
    assert torch.allclose(logits, reference(text[None]).logits[0], atol=1e-4)


def test_every_matrix_sees_the_inputs_that_it_has_in_the_model(tmp_path, monkeypatch):
    """Without any rounding, going layer by layer is the same as running the model."""
    save(tmp_path, hf_model(EVEN))
    texts = torch.randint(97, (4, 30), generator=torch.Generator().manual_seed(3))
    seen = []
    monkeypatch.setattr(gptq, "compensate", lambda weight, sums: seen.append(sums) or weight)
    round_model(tmp_path, texts, "cpu", say=lambda _: None)

    model = Model.load(tmp_path, "cpu", torch.float32)
    moments = gptq.Moments(model)
    pool = KVPool(EVEN, 30, 1, torch.float32, torch.device("cpu"))
    for text in texts:
        batch = replace(text_batch(30, "cpu", torch.float32), tokens=text)
        model.forward(batch, pool, GatherAttention(1))
    assert len(seen) == 4 * EVEN.num_layers + 1
    for found, expected in zip(seen, moments.sums.values(), strict=True):
        assert torch.allclose(found, expected, rtol=1e-3, atol=1e-3 * expected.abs().max().item())
    first = [model.norm(model.embed[t], "model.layers.0.input_layernorm.weight") for t in texts]
    assert torch.allclose(seen[0], sum(x.T @ x for x in first), rtol=1e-3, atol=1e-2)


def test_no_layer_stays_in_memory_when_the_next_one_comes(tmp_path, monkeypatch):
    """A 7B model filled a T4 after seven layers, because each waited for the garbage collector."""
    config, alive, left = replace(EVEN, num_layers=4), [], []

    class Watched(Model):
        def __init__(self, *args) -> None:
            super().__init__(*args)
            alive.append(weakref.ref(self))

    save(tmp_path, hf_model(config))
    monkeypatch.setattr(gptq, "Model", Watched)
    gc.disable()
    try:
        round_model(
            tmp_path,
            torch.randint(97, (2, 20)),
            "cpu",
            say=lambda _: left.append(sum(model() is not None for model in alive)),
        )
    finally:
        gc.enable()
    assert left == [0] * config.num_layers


KINDS = {
    "Qwen2.5": EVEN,
    "Qwen2.5 with an output matrix": replace(EVEN, tie_word_embeddings=False),
    "Qwen3": replace(QWEN3, hidden_size=96, intermediate_size=160, own_head_dim=32),
    "Llama 3": replace(LLAMA3, hidden_size=96, intermediate_size=160),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_rounded_model_can_be_saved_and_loaded(tmp_path, kind):
    config = KINDS[kind]
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    save(source, hf_model(config))
    others = [name for name in FILES if name != "config.json"]
    for name in others:
        (source / name).write_text(name)
    texts = torch.randint(97, (6, 40), generator=torch.Generator().manual_seed(2))
    weights = round_model(source, texts, "cpu", say=lambda _: None)
    gptq.save(weights, source, out)
    assert [(out / name).read_text() for name in others] == others
    model = Model.load(out, "cpu", torch.float16)
    whole = Model.load(source, "cpu", torch.float16)
    assert model.config == whole.config == config
    assert model.w.keys() == whole.w.keys()
    for name, w in whole.w.items():
        rounded = model.w[name]
        assert isinstance(rounded, FourBit) == (w.ndim == 2)
        if w.ndim == 2:
            assert rounded.shape == tuple(w.shape)
            near = (restore(quantize(w)).float() - w.float()).norm()
            assert (restore(rounded).float() - w.float()).norm() < 4 * near
        else:
            assert torch.equal(rounded, w)
    run = engine(model).run([Request(i, p, 5) for i, p in enumerate(prompts(3))])
    assert all(len(r.output) == 5 for r in run.requests)
