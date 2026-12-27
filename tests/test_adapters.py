"""Fine-tuned versions of a model, served together, against models with the changes built in."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from test_model import LLAMA3, QWEN3, TINY, hf_model, prompts

from flux.adapters import PARTS, Adapter, Bank, shapes
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache, MainMemory
from flux.model import Model
from flux.scheduler import Chunk, Request, SchedulerConfig

BLOCKS, SIZE = 200, 4
RANKS = {"poet": 4, "judge": 2, "clerk": 3}


def write_adapter(path, config, seed, rank, modules=None, strength=0.5, **settings):
    """The files that PEFT would write, with random contents."""
    g, tensors = torch.Generator().manual_seed(seed), {}
    for name, (inputs, outputs) in shapes(config).items():
        for module, size in zip(PARTS[name], outputs, strict=True):
            if modules is None or module.split(".")[1] in modules:
                for layer in range(config.num_layers):
                    start = f"base_model.model.model.layers.{layer}.{module}.lora_"
                    tensors[start + "A.weight"] = torch.randn(rank, inputs, generator=g)
                    tensors[start + "B.weight"] = strength * torch.randn(size, rank, generator=g)
    path.mkdir(exist_ok=True)
    save_file(tensors, path / "adapter_model.safetensors")
    raw = {"peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank, "bias": "none"}
    (path / "adapter_config.json").write_text(json.dumps(raw | settings))
    return tensors


def merged(model: Model, tensors: dict, scale: float) -> Model:
    """W + scale * B A, which is what an adapter means."""
    weights = {name: w.clone() for name, w in model.w.items()}
    for key in tensors:
        if key.endswith("lora_A.weight"):
            name = key.removeprefix("base_model.model.").replace("lora_A.weight", "weight")
            b = tensors[key.replace("lora_A", "lora_B")]
            weights[name] += scale * (b @ tensors[key]).to(weights[name])
    return Model(model.config, weights)


def run(model, requests, bank=None, main_memory=0, **settings):
    memory = MainMemory(main_memory) if main_memory else None
    executor = TorchExecutor(model, BLOCKS, SIZE, bank=bank, num_slots=main_memory)
    cache = KVCache(BLOCKS, SIZE, main_memory=memory)
    settings = {"max_running": 12, "max_step_tokens": 32} | settings
    result = Engine(executor, cache, SchedulerConfig(**settings)).run(requests)
    assert all(len(r.output) == r.max_new_tokens for r in result.requests)
    assert not cache._keys and not cache._first_parent
    return {r.id: r.output for r in result.requests}


@pytest.fixture(scope="module", params=[TINY, QWEN3, LLAMA3], ids=["qwen2", "qwen3", "llama3"])
def versions(request, tmp_path_factory):
    """The model, its adapters, and for each of them the model with the changes built in."""
    config, folder = request.param, tmp_path_factory.mktemp("adapters")
    model = Model(config, dict(hf_model(config).state_dict()))
    adapters, whole = {}, {None: model}
    for seed, (name, rank) in enumerate(RANKS.items()):
        rslora, some = name == "judge", ["q_proj", "down_proj"] if name == "clerk" else None
        tensors = write_adapter(
            folder / name, config, seed, rank, some, strength=0.4, use_rslora=rslora
        )
        adapters[name] = Adapter.load(folder / name, config, torch.float32)
        whole[name] = merged(model, tensors, 2 * rank**0.5 if rslora else 2.0)
    return model, adapters, whole


CASES = {
    "together": {},
    "one at a time": {"max_adapters": 1},
    "two at a time, overlapping": {"max_adapters": 2, "overlap": True},
    "guessing": {"draft_tokens": 3},
    "with main memory": {"main_memory": 60, "max_adapters": 2},
}


@pytest.mark.parametrize("case", CASES)
def test_each_request_gets_its_own_version_of_the_model(versions, case):
    model, adapters, whole = versions
    names, texts = [None, *RANKS], prompts(4, shared=9)
    requests = [
        Request(4 * i + j, text, 10, adapter=name)
        for i, text in enumerate(texts)
        for j, name in enumerate(names)
    ]
    settings = {"max_adapters": 3} | CASES[case]
    bank = Bank(model.config, adapters, settings["max_adapters"], model.embed)
    actual = run(model, requests, bank, **settings)
    expected = {}
    for j, name in enumerate(names):
        own = [Request(4 * i + j, text, 10) for i, text in enumerate(texts)]
        expected |= run(whole[name], own)
    assert actual == expected
    differ = [len({tuple(expected[4 * i + j]) for j in range(4)}) for i in range(len(texts))]
    assert min(differ) == 4, "the versions are meant to answer differently"


def test_versions_do_not_share_cached_prompts(versions):
    model, adapters, _ = versions
    text = prompts(1)[0] + list(range(20))
    names = ["poet", "judge", None, "poet", "judge", None]
    requests = [Request(i, text, 4, adapter=name) for i, name in enumerate(names)]
    bank = Bank(model.config, adapters, 3, model.embed)
    run(model, requests, bank, max_adapters=3, max_running=1)
    full = (len(text) - 1) // SIZE * SIZE
    assert [r.cached_tokens for r in requests] == [0, 0, 0, full, full, full]


def test_the_adapters_that_were_used_last_stay_on_the_gpu(versions):
    model, adapters, _ = versions
    bank, copied = Bank(model.config, adapters, 2, model.embed), []
    copy = bank._copy
    bank._copy = lambda adapter, slot: copied.append(slot) or copy(adapter, slot)
    assert bank.bring(["poet", "poet"]) == {"poet": 0}
    assert bank.bring(["judge", "poet"]) == {"judge": 1, "poet": 0}
    assert bank.bring(["judge"]) == {"judge": 1} and copied == [0, 1]
    assert bank.bring(["clerk", "judge"]) == {"clerk": 0, "judge": 1}
    assert bank.bring(["poet"]) == {"poet": 1} and copied == [0, 1, 0, 1]
    bank.bring(["clerk"])
    assert bank.bring(["judge"]) == {"judge": 1}  # and not in the place of clerk
    bank.bring(["clerk"])
    assert bank.bring(["poet"]) == {"poet": 1}
    with pytest.raises(ValueError, match="only 2 slots"):
        bank.bring(RANKS)
    # A smaller adapter leaves nothing behind of the larger one before it.
    fresh = Bank(model.config, adapters, 2, model.embed)
    assert bank.bring(["judge", "poet"]) == fresh.bring(["judge", "poet"]) and copied[-1] == 0
    for name in PARTS:
        for one, other in ((bank.a, fresh.a), (bank.b, fresh.b)):
            assert one[name].equal(other[name])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_half_precision_on_a_gpu_stays_close(versions):
    model, adapters, whole = versions
    half = Model(model.config, {k: w.half().to("mps") for k, w in model.w.items()})
    bank = Bank(model.config, {k: a for k, a in adapters.items()}, 3, half.embed)
    x = torch.randn(9, model.config.hidden_size, generator=torch.manual_seed(0))
    names = ["judge", None, "poet", "clerk", "poet", None, "judge", "judge", "clerk"]
    places = bank.bring(name for name in names if name)
    slots = torch.tensor([places.get(name, -1) for name in names], device="mps")
    y = half.linear(x.half().to("mps"), half.gate_up[1])
    in_use = bank.in_use(slots, 3)
    y = in_use.change(y, x.half().to("mps"), "gate_up", 1)
    expected = torch.stack(
        [whole[name].linear(x[i], whole[name].gate_up[1]) for i, name in enumerate(names)]
    )
    torch.testing.assert_close(y.float().cpu(), expected, atol=1e-2, rtol=1e-2)


def test_adapters_that_would_be_applied_wrongly_are_refused(tmp_path):
    def refused(match, extra=None, drop=(), **settings):
        tensors = write_adapter(tmp_path / "x", TINY, 0, 4, **settings)
        if extra or drop:
            tensors = {k: w for k, w in tensors.items() if k not in drop} | (extra or {})
            save_file(tensors, tmp_path / "x" / "adapter_model.safetensors")
        with pytest.raises(ValueError, match=match):
            Adapter.load(tmp_path / "x", TINY, torch.float32)

    start = "base_model.model.model.layers.0.self_attn.q_proj.lora_"
    refused("only LoRA", peft_type="IA3")
    refused("use_dora", use_dora=True)
    refused("modules_to_save", modules_to_save=["lm_head"])
    refused("rank_pattern", rank_pattern={"q_proj": 2})
    refused("biases", bias="all")
    refused("cannot|not a part", extra={"base_model.model.lm_head.lora_A.weight": torch.ones(4, 4)})
    refused("shape", extra={start + "A.weight": torch.ones(4, 7)})
    refused("only half", drop=[start + "B.weight"])


def test_only_the_places_that_a_step_uses_are_read(versions):
    model, adapters, _ = versions
    bank = Bank(model.config, adapters, 3, model.embed)
    executor, cache = TorchExecutor(model, BLOCKS, SIZE, bank=bank), KVCache(BLOCKS, SIZE)
    bank.bring(RANKS)
    for i, name in enumerate(RANKS):
        request = Request(i, [1, 2, 3], 5, adapter=name)
        cache.admit(i, request.tokens)
        cache.grow(i, 3)
        batch = executor.build([Chunk(request, 0, 3)], cache)
        assert batch.adapters.mine["o"].shape == (3, (i + 1) * bank.rank)
        assert batch.adapters.mine["o"].sum() == 3 * bank.rank


def test_adapters_need_an_engine_with_room_for_them(versions):
    model, adapters, _ = versions
    with pytest.raises(ValueError, match="no room"):
        run(model, [Request(0, [1, 2], 3, adapter="poet")])
    invariant = Model(model.config, dict(model.w))
    invariant.make_invariant()
    bank = Bank(model.config, adapters, 3, model.embed)
    with pytest.raises(ValueError, match="adapters need"):
        TorchExecutor(invariant, BLOCKS, SIZE, bank=bank)


def test_the_two_halves_that_the_model_joins_are_those_of_the_adapter():
    """The bank relies on the order in which the model joins its products."""
    config = replace(TINY, num_layers=1)
    model = Model(config, dict(hf_model(config).state_dict()))
    joined = {"qkv": model.qkv[0], "gate_up": model.gate_up[0]}
    for name, weight in joined.items():
        parts = [model.w[f"model.layers.0.{module}.weight"] for module in PARTS[name]]
        assert weight.equal(torch.cat(parts))
        assert shapes(config)[name] == (weight.shape[1], tuple(len(p) for p in parts))


def test_clients_choose_an_adapter_by_its_name(tmp_path):
    """The whole server, started as a user would."""
    pytest.importorskip("tokenizers")
    from test_fleet import ask, free_port, start, wait_for
    from test_server import VOCAB, write_snapshot

    from flux.chat import Text

    config, base, port = replace(TINY, vocab_size=VOCAB), tmp_path / "base", free_port()
    hf_model(config).save_pretrained(base)
    write_snapshot(base)
    whole = {"base": Model.load(base, "cpu", torch.float32)}
    for seed, name in enumerate(RANKS):
        tensors = write_adapter(tmp_path / name, config, seed, 4, strength=0.4)
        whole[name] = merged(whole["base"], tensors, 2.0)
    options = ["--model", str(base), "--device", "cpu", "--kv-gb", "0.001"]
    options += ["--adapters-at-once", "2", "--adapters"]
    options += [f"{name}={tmp_path / name}" for name in RANKS]
    server = start("flux.server", port, *options)

    def is_up() -> bool:
        try:
            return ask(port, "/health")[0] == 200
        except OSError:
            return False

    def complete(name: str | None) -> tuple[int, dict]:
        body = {"prompt": [5, 6, 7, 8, 9], "max_tokens": 12, "ignore_eos": True, "model": name}
        status, reply = ask(port, "/v1/completions", body)
        return status, json.loads(reply)

    try:
        wait_for(is_up)
        listed = json.loads(ask(port, "/v1/models")[1])["data"]
        assert [m["id"] for m in listed] == [*whole]
        names = [*whole] * 3
        with ThreadPoolExecutor(12) as pool:
            replies = list(pool.map(complete, names))
        text = Text.load(base)
        for name, (status, reply) in zip(names, replies, strict=True):
            tokens = run(whole[name], [Request(0, [5, 6, 7, 8, 9], 12)])[0]
            assert (status, reply["model"]) == (200, name)
            assert reply["choices"][0]["text"] == "".join(text.pieces(tokens))
        assert complete(None)[1]["model"] == "base"
        status, reply = complete("nobody")
        assert status == 400 and "nobody" in reply["error"]["message"]
    finally:
        server.kill()
        server.wait()
