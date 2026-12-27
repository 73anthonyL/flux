"""Numerical tests against Hugging Face's models, and of the engine against itself."""

import json
import os
import random
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from flux import scheduler
from flux.config import ModelConfig, RopeScaling, find_model
from flux.engine import Engine
from flux.executor import TorchExecutor, choose
from flux.invariant import Invariant
from flux.kv_cache import KVCache
from flux.model import Model
from flux.paged_attention import GatherAttention, MetalAttention
from flux.scheduler import Chunk, Policy, Request, SchedulerConfig

transformers = pytest.importorskip("transformers")

TINY = ModelConfig(
    vocab_size=97,
    hidden_size=48,
    num_layers=3,
    num_heads=6,
    num_kv_heads=2,
    intermediate_size=80,
    rope_theta=10_000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)


QWEN3 = replace(TINY, qkv_bias=False, qk_norm=True, own_head_dim=12)  # 72 for all heads, not 48
LLAMA3 = replace(TINY, qkv_bias=False, rope_scaling=RopeScaling(8.0, 1.0, 4.0, 128))


def hf_model(config: ModelConfig):
    torch.manual_seed(0)
    rope = {"rope_type": "default", "rope_theta": config.rope_theta}
    if config.rope_scaling:
        rope |= {"rope_type": "llama3", **asdict(config.rope_scaling)}
    kind = "Qwen3" if config.qk_norm else "Qwen2" if config.qkv_bias else "Llama"
    own = {"head_dim": config.own_head_dim} if config.own_head_dim else {}
    model = getattr(transformers, f"{kind}ForCausalLM")(
        getattr(transformers, f"{kind}Config")(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_layers,
            num_attention_heads=config.num_heads,
            num_key_value_heads=config.num_kv_heads,
            intermediate_size=config.intermediate_size,
            rope_parameters=rope,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=config.tie_word_embeddings,
            **own,
        )
    )
    for name, w in model.named_parameters():
        if name.endswith(".bias"):  # they start as zeros, which would hide a missing one
            torch.nn.init.normal_(w, std=0.2)
        elif name.endswith(("q_norm.weight", "k_norm.weight")):  # and these as ones
            torch.nn.init.uniform_(w, 0.5, 2.0)
    return model.eval()


@pytest.fixture(scope="module")
def tiny():
    reference = hf_model(TINY)
    return reference, Model(TINY, dict(reference.state_dict()))


def engine(model: Model, num_blocks=200, prefix_caching=True, **config) -> Engine:
    config = {"max_running": 16, "max_step_tokens": 32, **config}
    cache = KVCache(num_blocks, block_size=4, prefix_caching=prefix_caching)
    return Engine(TorchExecutor(model, num_blocks, 4), cache, SchedulerConfig(**config))


def prompts(count: int, shared: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(1)
    prefix = torch.randint(97, (shared,), generator=g).tolist()
    lengths = torch.randint(1, 40, (count,), generator=g).tolist()
    return [prefix + torch.randint(97, (n,), generator=g).tolist() for n in lengths]


PLAIN_ATTENTION = torch.nn.functional.scaled_dot_product_attention


def attention_with_the_flaw(q, k, v, attn_mask):
    """PyTorch 2.11's kernel for NVIDIA GPUs works on 32 queries at a time. If heads share their
    keys, a query that is alone in the last 32 gets the mask of the first one."""
    if q.shape[-2] > 1 and q.shape[-2] % 32 == 1 and k.stride(1) == 0:
        attn_mask = torch.cat((attn_mask[:-1], attn_mask[:1]))
    return PLAIN_ATTENTION(q, k, v, attn_mask=attn_mask)


@pytest.mark.parametrize("length", [2, 32, 33, 34, 65, 97])
def test_the_last_token_of_a_prompt_sees_all_of_it(tiny, monkeypatch, length):
    """On a T4, 95% of the answers began with nonsense after a chunk of 33, 65, 97... tokens."""
    reference, model = tiny
    prompt = torch.randint(97, (length,), generator=torch.Generator().manual_seed(1))
    expected = reference(prompt[None]).logits[0, -1].log_softmax(-1).topk(5)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", attention_with_the_flaw
    )
    request = Request(0, prompt.tolist(), 1)
    request.alternatives = 5
    engine(model, max_step_tokens=128).run([request])
    tokens, logprobs = zip(*request.likely[length].top, strict=True)
    assert list(tokens) == expected.indices.tolist()
    assert logprobs == pytest.approx(expected.values.tolist(), abs=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_prompts_of_every_length_on_a_gpu(tiny):
    reference, _ = tiny
    model = Model(TINY, {k: w.to("cuda", torch.float16) for k, w in reference.state_dict().items()})
    asked = [Request(0, torch.randint(97, (n,)).tolist(), 1) for n in range(1, 101)]
    for request in asked:
        request.alternatives = 97
        engine(model, max_step_tokens=128).run([request])
        expected = reference(torch.tensor([request.prompt])).logits[0, -1].log_softmax(-1)
        for token, logprob in request.likely[len(request.prompt)].top:
            assert logprob == pytest.approx(expected[token].item(), abs=0.1), len(request.prompt)


@pytest.mark.parametrize("way", ["plain", "guessing", "overlapped", "invariant"])
def test_reported_probabilities_are_those_of_the_model(way, monkeypatch):
    """Also of prompts that are cut in pieces, preempted, or already cached by others."""
    reference = hf_model(TINY)
    model = Model(TINY, dict(reference.state_dict()))
    if way == "invariant":
        model.product = Invariant()
    guess = scheduler.guess  # which is seldom wrong here, so add some nonsense
    monkeypatch.setattr(scheduler, "guess", lambda r, count: guess(r, count) or (5, 6, 7)[:count])
    options = {"guessing": {"draft_tokens": 3}, "overlapped": {"overlap": True}}.get(way, {})
    asked = [Request(i, p * 2, 12, temperature=i % 2) for i, p in enumerate(prompts(16, shared=9))]
    for request in asked:
        request.alternatives = [None, 0, 2, 5][request.id % 4]
        request.echo = request.id % 3 > 0
    run = engine(model, num_blocks=70, **options).run(asked)
    assert run.preemptions and sum(r.cached_tokens for r in asked)
    if way == "guessing":
        assert sum(r.accepted_tokens for r in asked) and any(
            r.accepted_tokens < r.guessed_tokens for r in asked
        )
    for r in asked:
        if r.alternatives is None:
            assert not r.likely
            continue
        with torch.inference_mode():
            logits = reference(torch.tensor([r.tokens])).logits[0]
        expected = logits.log_softmax(-1)
        first = 1 if r.judged else len(r.prompt)
        assert {*range(first, len(r.tokens))} <= r.likely.keys()
        assert min(r.likely) == first
        for at in range(first, len(r.tokens)):
            logprob, top = r.likely[at]
            assert logprob == pytest.approx(expected[at - 1, r.tokens[at]].item(), abs=1e-4)
            values, tokens = expected[at - 1].topk(r.alternatives)
            assert [t for t, _ in top] == tokens.tolist()
            assert [v for _, v in top] == pytest.approx(values.tolist(), abs=1e-4)


def logits_through_engine(model: Model, tokens: list[int], step_tokens: int) -> torch.Tensor:
    """Final-position logits after feeding `tokens` in chunks through the paged cache."""
    e = engine(model, max_running=1, max_step_tokens=step_tokens)
    seen = []
    forward = model.forward
    model.forward = lambda *args: seen.append(forward(*args)) or seen[-1]
    try:
        e.run([Request(0, tokens, 1)])
    finally:
        del model.forward
    return seen[-1][-1]


@pytest.mark.parametrize("step_tokens", [1, 3, 7, 64])
def test_logits_match_hugging_face_for_any_chunking(tiny, step_tokens):
    reference, model = tiny
    tokens = prompts(1)[0] + list(range(20))
    with torch.inference_mode():
        expected = reference(torch.tensor([tokens])).logits[0, -1]
    actual = logits_through_engine(model, tokens, step_tokens)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("config", [QWEN3, LLAMA3], ids=["qwen3", "llama3"])
@pytest.mark.parametrize("tied", [True, False])
def test_other_architectures_match_hugging_face_from_their_files(config, tied, tmp_path):
    config = replace(config, tie_word_embeddings=tied)
    reference = hf_model(config)
    reference.save_pretrained(tmp_path)
    model = Model.load(tmp_path, "cpu", torch.float32)
    assert model.config == config
    matrices = [w for name, w in model.w.items() if "layers" in name and w.ndim == 2]
    assert config.block_params == sum(w.numel() for w in matrices)
    tokens = torch.randint(97, (300,), generator=torch.manual_seed(2)).tolist()
    with torch.inference_mode():
        expected = reference(torch.tensor([tokens])).logits[0, -1]
    for step_tokens in (7, 64):
        actual = logits_through_engine(model, tokens, step_tokens)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    # And one token at a time, which goes through the decode attention.
    requests = [Request(i, p, 12) for i, p in enumerate(prompts(6))]
    outputs = {r.id: r.output for r in engine(model).run(requests).requests}
    for request in requests:
        with torch.inference_mode():
            whole = torch.tensor([request.prompt + outputs[request.id]])
            best = reference(whole).logits[0, len(request.prompt) - 1 : -1].argmax(-1)
        assert outputs[request.id] == best.tolist()


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "mixtral"},
        {"attention_bias": True},
        {"use_sliding_window": True},
        {"hidden_act": "gelu"},
        {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4, "factor": 4.0}},
    ],
)
def test_a_model_that_would_be_computed_wrongly_is_refused(change, tmp_path):
    hf_model(QWEN3).config.save_pretrained(tmp_path)
    assert ModelConfig.from_hf(tmp_path) == QWEN3
    file = tmp_path / "config.json"
    file.write_text(json.dumps(json.loads(file.read_text()) | change))
    with pytest.raises(ValueError, match="supported"):
        ModelConfig.from_hf(tmp_path)


def test_each_guess_is_judged_on_exactly_the_text_before_it(tiny):
    reference, model = tiny
    tokens, draft = list(range(30, 40)), (3, 90, 41, 7, 7, 60)  # crosses two block boundaries
    cache, request = KVCache(20, 4), Request(0, tokens, 9)
    executor = TorchExecutor(model, 20, 4)
    cache.admit(0, tokens)
    cache.grow(0, len(tokens) + len(draft))
    executor.run([Chunk(request, 0, 9)], cache)
    batch = executor.build([Chunk(request, 9, 1, draft)], cache)
    actual = model.forward(batch, executor.pool, executor.decode_attention)
    with torch.inference_mode():
        expected = reference(torch.tensor([[*tokens, *draft]])).logits[0, 9:]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_norm_survives_values_whose_squares_overflow_float16(tiny):
    x = torch.full((1, TINY.hidden_size), 1000.0)
    model = Model(TINY, {k: v.half() for k, v in tiny[1].w.items()})
    name = "model.norm.weight"
    torch.testing.assert_close(model.norm(x.half(), name).float(), tiny[1].norm(x, name))


def expected_outputs(reference, texts: list[list[int]], new: int) -> list[list[int]]:
    out = []
    for text in texts:
        ids = list(text)
        with torch.inference_mode():
            for _ in range(new):
                ids.append(int(reference(torch.tensor([ids])).logits[0, -1].argmax()))
        out.append(ids[len(text) :])
    return out


@pytest.mark.parametrize("policy", list(Policy))
@pytest.mark.parametrize("num_blocks,prefix_caching", [(400, False), (400, True), (40, True)])
def test_batched_output_equals_one_at_a_time(tiny, policy, num_blocks, prefix_caching):
    """Batching, chunking, sharing and preemption may change timing but never the tokens."""
    reference, model = tiny
    texts = prompts(12, shared=18)
    e = engine(model, num_blocks=num_blocks, prefix_caching=prefix_caching, policy=policy)
    run = e.run([Request(i, t, 16) for i, t in enumerate(texts)])
    actual = [r.output for r in sorted(run.requests, key=lambda r: r.id)]
    assert actual == expected_outputs(reference, texts, 16)
    if num_blocks == 40:
        assert run.preemptions > 0, "this case is meant to exercise preemption"
    if prefix_caching and policy is Policy.CHUNKED:
        assert sum(r.cached_tokens for r in run.requests) > 0


def test_sampling_follows_the_requested_distribution():
    logits = torch.tensor([0.5, 1.0, 0.0, -1.0, 2.0])
    draws = 20_000
    for temperature, top_p in ((1.0, 1.0), (0.5, 1.0), (1.0, 0.8), (2.0, 0.0)):
        requests = [
            Request(i, [0], 1, temperature=temperature, top_p=top_p, seed=i) for i in range(draws)
        ]
        counts = choose(logits.expand(draws, -1), requests).bincount(minlength=5) / draws
        p = (logits / temperature).softmax(-1)
        likelier = (p[None] * (p[None] > p[:, None])).sum(-1)
        expected = p * ((likelier < top_p) | (likelier == 0))  # the likeliest is always kept
        torch.testing.assert_close(counts, expected / expected.sum(), atol=0.015, rtol=0)


def test_each_position_gets_its_own_draw():
    flat = torch.zeros(1, 1000)
    seen = {int(choose(flat, [Request(0, [0] * n, 1, temperature=1.0)])) for n in range(1, 21)}
    assert len(seen) > 15


def test_tokens_that_are_nearly_equally_likely_do_not_trade_places():
    """Another batch rounds differently. If that changed a draw, a router could not let another
    server repeat an answer."""
    requests = [Request(i, [0], 1, temperature=0.8, seed=i) for i in range(300)]
    one, other = (1e-6 * torch.randn(300, 200, generator=torch.manual_seed(i)) for i in range(2))
    assert (one.argmax(-1) != other.argmax(-1)).sum() > 290  # their order is nothing but rounding
    assert choose(one, requests).equal(choose(other, requests))


def test_a_draw_that_rounds_to_one_takes_the_last_token_that_is_possible(monkeypatch):
    monkeypatch.setattr(random.Random, "random", lambda _: 1 - 2**-53)
    logits = torch.randn(200, 50, generator=torch.manual_seed(0))
    logits[:, 40:] = float("-inf")  # as a schema does
    requests = [Request(i, [0], 1, temperature=1.0) for i in range(200)]
    assert choose(logits, requests).tolist() == [39] * 200


def test_a_neighbour_with_a_limit_changes_nothing():
    """The running sum of many rounded probabilities can reach 1 before the last of them."""
    logits = torch.randn(64, 100_000, generator=torch.manual_seed(0))
    limited = Request(64, [0], 1, temperature=1.0, top_p=0.9)
    for seed in range(4):
        requests = [Request(i, [0], 1, temperature=1.0, seed=64 * seed + i) for i in range(64)]
        beside = choose(logits, [*requests[:-1], limited])
        assert beside[:-1].equal(choose(logits, requests)[:-1])


def test_sampled_outputs_do_not_depend_on_batching_or_preemption(tiny):
    def requests():
        settings = [{}, {"temperature": 1.0, "seed": 3}, {"temperature": 0.7, "top_p": 0.5}]
        return [Request(i, t, 16, **settings[i % 3]) for i, t in enumerate(prompts(12))]

    alone = {}
    for r in requests():
        alone |= {r.id: engine(tiny[1]).run([r]).requests[0].output}
    crowded = engine(tiny[1], num_blocks=40, prefix_caching=False, admission_reserve=0.0)
    run = crowded.run(requests())
    assert run.preemptions > 0
    assert {r.id: r.output for r in run.requests} == alone


@pytest.mark.parametrize("match", [1, 3])  # after one token most guesses are wrong
@pytest.mark.parametrize("num_blocks", [400, 40])
def test_guessing_ahead_never_changes_the_output(tiny, num_blocks, match, monkeypatch):
    """Greedy or sampled, crowded or not, and whether or not a stop token cuts it short."""
    monkeypatch.setattr("flux.speculation.MATCH", match)
    settings = [
        {},
        {"temperature": 0.6, "seed": 5},
        {"temperature": 1.0, "top_p": 0.4},
        {"stop_tokens": frozenset(range(12))},
    ]
    runs = []
    for draft_tokens in (0, 6):
        texts = [t * 3 for t in prompts(12)]  # something to find
        texts = [t[:60] for t in texts]
        e = engine(
            tiny[1], num_blocks, draft_tokens=draft_tokens, max_step_tokens=64, admission_reserve=0
        )
        runs.append(e.run([Request(i, t, 40, **settings[i % 4]) for i, t in enumerate(texts)]))
    plain, guessing = ({r.id: r.output for r in run.requests} for run in runs)
    assert guessing == plain
    accepted = sum(r.accepted_tokens for r in runs[1].requests)
    guessed = sum(r.guessed_tokens for r in runs[1].requests)
    assert accepted > 0
    if match == 1:
        assert accepted < guessed / 2, "this case is meant to exercise wrong guesses"
    steps = [sum(len(set(r.token_times)) for r in run.requests) for run in runs]
    assert steps[1] == steps[0] - accepted, "every right guess should save its request a step"
    if num_blocks == 40:
        assert runs[1].preemptions > 0


DEVICES = (
    ["cpu"] + ["mps"] * torch.backends.mps.is_available() + ["cuda"] * torch.cuda.is_available()
)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_blocks", [400, 40])
def test_overlapping_steps_never_changes_the_output(tiny, num_blocks, device):
    """The tokens of a launched step go into the next one without passing through the CPU."""
    model = Model(TINY, {k: v.to(device) for k, v in tiny[1].w.items()})
    settings = [
        {},
        {"temperature": 0.6, "seed": 5},
        {"temperature": 1.0, "top_p": 0.4},
        {"stop_tokens": frozenset(range(12))},
    ]
    runs = []
    for overlap in (False, True):
        config = {"overlap": overlap, "max_step_tokens": 64, "admission_reserve": 0}
        requests = [Request(i, t, 40, **settings[i % 4]) for i, t in enumerate(prompts(12))]
        runs.append(engine(model, num_blocks, **config).run(requests))
    plain, overlapped = ({r.id: r.output for r in run.requests} for run in runs)
    assert overlapped == plain
    assert any(len(output) < 40 for output in plain.values()), "nothing stopped early"
    if num_blocks == 40:
        assert runs[1].preemptions > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_launching_a_step_never_waits_for_the_gpu(tiny):
    model = Model(TINY, {k: v.to("cuda", torch.float16) for k, v in tiny[1].w.items()})
    e = engine(model, overlap=True)
    launch = e.executor.launch

    def strict_launch(plan, cache):
        torch.cuda.set_sync_debug_mode("error")
        try:
            return launch(plan, cache)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    e.executor.launch = strict_launch
    settings = [{}, {"temperature": 0.8, "top_p": 0.9}]
    run = e.run([Request(i, t, 16, **settings[i % 2]) for i, t in enumerate(prompts(12))])
    assert len(run.requests) == 12


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")
def test_in_place_kernel_does_not_change_the_output():
    config = replace(TINY, hidden_size=192)  # the kernel needs 32 channels per head
    model = Model(config, {k: v.half().to("mps") for k, v in hf_model(config).state_dict().items()})
    outputs = []
    for attention in (GatherAttention(4), None):
        cache, settings = KVCache(200, 4), SchedulerConfig(max_running=16, max_step_tokens=32)
        e = Engine(TorchExecutor(model, 200, 4, attention), cache, settings)
        run = e.run([Request(i, t, 16) for i, t in enumerate(prompts(12, shared=18))])
        outputs.append({r.id: r.output for r in run.requests})
    assert isinstance(e.executor.decode_attention, MetalAttention)
    assert outputs[0] == outputs[1]


MODEL_DIR = os.environ.get("FLUX_TEST_MODEL")


def test_a_model_is_a_directory_or_a_name_on_hugging_face(tmp_path, monkeypatch):
    asked = []

    def download(name, allow_patterns):
        asked.append((name, allow_patterns))
        return str(tmp_path / "snapshots" / "0a1b")

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Qwen" / "mine").mkdir(parents=True)
    assert find_model("Qwen/mine") == (Path("Qwen/mine"), "mine")  # what is here comes first
    monkeypatch.chdir("Qwen/mine")
    assert find_model(".") == (Path("."), "mine")
    for typo in ("model", "./a/b", "../b", "/no/where", "/where", "a/b/c"):
        with pytest.raises(FileNotFoundError, match="not a directory"):
            find_model(typo)
    assert not asked
    path, name = find_model("Qwen/Qwen3-0.6B")
    assert (path.name, name) == ("0a1b", "Qwen/Qwen3-0.6B")
    ((wanted, patterns),) = asked
    assert wanted == name and "*.safetensors" in patterns and "*.bin" not in patterns


@pytest.mark.skipif(not MODEL_DIR, reason="set FLUX_TEST_MODEL to a Qwen2.5 snapshot directory")
def test_real_weights_match_hugging_face_on_the_first_layers(tmp_path):
    """Real checkpoint, truncated to 3 layers so it runs on a small machine."""
    import json

    source = Path(MODEL_DIR)
    for file in source.iterdir():
        if file.name != "config.json":
            (tmp_path / file.name).symlink_to(file.resolve())
    raw = json.loads((source / "config.json").read_text())
    raw["num_hidden_layers"] = 3
    (tmp_path / "config.json").write_text(json.dumps(raw))

    # The checkpoint is bfloat16, so this load stays memory-mapped. Only the kept part of the
    # vocabulary and the first layers are ever converted to float32.
    loaded = Model.load(tmp_path, "cpu", torch.bfloat16)
    config = replace(loaded.config, vocab_size=20_000)
    weights = {
        name: (w[: config.vocab_size] if "embed_tokens" in name else w).float()
        for name, w in loaded.w.items()
    }
    model = Model(config, weights)
    reference = hf_model(config)
    missing, unexpected = reference.load_state_dict(weights, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    tokens = [9707, 11, 1246, 653, 498, 653, 30, 358, 2776, 264, 4128, 1614, 13] * 3
    with torch.inference_mode():
        expected = reference(torch.tensor([tokens])).logits[0, -1]
    actual = logits_through_engine(model, tokens, 16)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
