"""Reinforcement learning: the trainer against Hugging Face's gradients, and against the engine."""

import pytest
import torch
from test_model import LLAMA3, QWEN3, TINY, hf_model

from flux.adapters import PARTS, Adapter, shapes
from flux.model import Model
from flux.scheduler import Request
from flux.training import Policy, Trainer, Writer, advantages, portions, train


def texts(count=5, seed=3):
    g = torch.Generator().manual_seed(seed)

    def some(least, most):
        n = int(torch.randint(least, most, (1,), generator=g))
        return torch.randint(97, (n,), generator=g).tolist()

    return [(some(1, 30), some(1, 20)) for _ in range(count)]


def learned(model, seed=5, rank=3):
    """A policy that has already changed, since the first one changes nothing."""
    policy, g = Policy(model, rank=rank, alpha=6.0, seed=1), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, (_, outputs) in shapes(model.config).items():
            own = torch.block_diag(*(torch.ones(rank, n) for n in outputs))
            b = policy.b[name]
            b.copy_(0.1 * torch.randn(b.shape, generator=g) * own)
    return policy


def places(config):
    """Every adapted matrix: product, layer, name, rows of the adapter and columns of its B."""
    for name, (_, outputs) in shapes(config).items():
        begin = 0
        for part, (module, size) in enumerate(zip(PARTS[name], outputs, strict=True)):
            for layer in range(config.num_layers):
                weight = f"model.layers.{layer}.{module}.weight"
                yield name, layer, weight, slice(part * 3, part * 3 + 3), slice(begin, begin + size)
            begin += size


@pytest.fixture(params=[TINY, QWEN3, LLAMA3], ids=["qwen2", "qwen3", "llama3"])
def pair(request):
    """A policy, and Hugging Face's model with the same changes built into its weights."""
    reference = hf_model(request.param)
    policy = learned(Model(request.param, {n: w.clone() for n, w in hf_state(reference)}))
    weights = dict(reference.named_parameters())
    with torch.no_grad():
        for name, layer, weight, rows, columns in places(request.param):
            a, b = policy.a[name][layer, rows], policy.b[name][layer, rows, columns]
            weights[weight] += policy.scale * b.T @ a
    return policy, reference, weights


def hf_state(reference):
    return reference.state_dict().items()


def by_hugging_face(reference, pairs):
    out = []
    for prompt, answer in pairs:
        logits = reference(torch.tensor([prompt + answer])).logits[0, len(prompt) - 1 : -1]
        out.append(logits.log_softmax(-1).gather(-1, torch.tensor(answer)[:, None])[:, 0])
    return torch.cat(out)


def test_probabilities_match_hugging_face(pair):
    policy, reference, _ = pair
    pairs = texts()
    torch.testing.assert_close(
        policy.logprobs(pairs), by_hugging_face(reference, pairs), atol=2e-5, rtol=1e-4
    )


def test_gradients_match_hugging_face(pair):
    """With W = W0 + s B'A, the gradients of A and B follow from that of W, which Hugging Face's
    model computes without knowing of adapters."""
    policy, reference, weights = pair
    pairs = texts()
    factors = torch.randn(sum(len(a) for _, a in pairs), generator=torch.Generator().manual_seed(2))
    (policy.logprobs(pairs) * factors).sum().backward()
    (by_hugging_face(reference, pairs) * factors).sum().backward()
    for name, layer, weight, rows, columns in places(policy.model.config):
        g = weights[weight].grad
        a, b = policy.a[name], policy.b[name]
        expected_a = policy.scale * b[layer, rows, columns] @ g
        expected_b = policy.scale * a[layer, rows] @ g.T
        for mine, its in (
            (a.grad[layer, rows], expected_a),
            (b.grad[layer, rows, columns], expected_b),
        ):
            assert its.abs().max() > 1e-4
            torch.testing.assert_close(mine, its, atol=1e-4 * its.abs().max().item(), rtol=1e-3)
    for name, (_, outputs) in shapes(policy.model.config).items():
        own = torch.block_diag(*(torch.ones(3, n) for n in outputs))
        assert not (policy.b[name].grad * (1 - own)).any()  # q has no say in what k becomes


def test_the_first_answers_are_those_of_the_model_as_it_was():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    prompts = [p for p, _ in texts()]
    plain, adapted = Writer(model, 800, 8, 32, 4), Writer(model, 800, 8, 32, 4)
    adapted.use(Policy(model).adapter())
    answers = [w.write(prompts, 2, most_tokens=12, seed=4) for w in (plain, adapted)]
    assert answers[0] == answers[1]
    assert len({tuple(a.tokens) for a in answers[0]}) == len(answers[0])  # no seed twice


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_engine_and_the_trainer_see_the_same_model(dtype):
    """Also after the adapter changed, when the cache is full of what the older one computed."""
    state = {n: w.to(dtype) for n, w in hf_model(TINY).state_dict().items()}
    model = Model(TINY, state)
    prompts = [p * 3 for p, _ in texts()]
    writer = Writer(model, 4000, 8, 64, 4)
    written = []
    for seed in (5, 6, 7):
        policy = learned(model, seed)
        writer.use(policy.adapter())
        answers = writer.write(prompts, 2, most_tokens=10, seed=1, report=10)
        for a in answers:
            with torch.no_grad():
                mine = policy.logprobs([(prompts[a.question], a.tokens)])
            most = 1e-4 if dtype == torch.float32 else 0.1
            torch.testing.assert_close(mine, torch.tensor(a.logprobs), atol=most, rtol=0)
        written.append([a.tokens for a in answers])
    assert written[0] != written[1] != written[2]


def test_answers_to_the_same_question_share_its_prompt():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    writer = Writer(model, 4000, 64, 64, 4)
    computed = []
    launch = writer.executor.launch

    def watch(plan, cache):
        computed.append(sum(c.count for c in plan))
        return launch(plan, cache)

    writer.executor.launch = watch
    writer.write([[7] * 40, [8] * 40], times=8, most_tokens=2)
    # Without sharing, 16 prompts of 40 tokens and a second token for each. Some answers start while
    # the rest of their prompt is still being computed, so not everything can be shared.
    assert sum(computed) < (16 * 40 + 16) / 3


def test_an_adapter_cannot_change_while_somebody_is_answered():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    writer, policy = Writer(model, 800, 8, 32, 4), Policy(model)
    writer.use(policy.adapter())
    writer.engine.scheduler.add(Request(0, [1, 2, 3], 4, adapter=writer.name))
    with pytest.raises(RuntimeError, match="still answers"):
        writer.use(policy.adapter())


def test_a_name_belongs_to_one_adapter():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    writer = Writer(model, 800, 8, 32, 4)
    writer.use(Policy(model).adapter())
    bank = writer.executor.worker.bank
    with pytest.raises(ValueError, match="already the name"):
        bank.replace({writer.name: Policy(model).adapter()})
    with pytest.raises(ValueError, match="only room"):
        bank.replace({"larger": Policy(model, rank=64).adapter()})


def test_a_saved_adapter_is_the_one_that_was_trained(pair, tmp_path):
    policy, _, _ = pair
    policy.save(tmp_path, base="tiny")
    read, kept = Adapter.load(tmp_path, policy.model.config, torch.float32), policy.adapter()
    assert read.rank == kept.rank
    for name in kept.a:
        torch.testing.assert_close(read.a[name], kept.a[name])
        torch.testing.assert_close(read.b[name], kept.b[name])


def test_advantages_compare_answers_to_the_same_question():
    better = advantages([1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], times=4).view(3, 4)
    assert better[0].tolist() == pytest.approx([3**0.5, *[-(3**-0.5)] * 3])
    assert not better[1].any()
    assert better[2].tolist() == pytest.approx([-1, -1, 1, 1])
    for reward in (0.1, 0.7, 1 / 3, 123.4):
        assert not advantages([reward] * 7, times=7).any()


def test_portions_hold_every_text_once_and_stay_small():
    lengths = [5, 90, 30, 31, 7, 200, 1, 64]
    some = [*portions(lengths, 100)]
    assert sorted(i for p in some for i in p) == [*range(8)]
    assert all(len(p) == 1 or len(p) * max(lengths[i] for i in p) <= 100 for p in some)
    assert len(some) < 8


def small_trainer(dtype=torch.float32, rate=2e-2):
    state = {n: w.to(dtype) for n, w in hf_model(TINY).state_dict().items()}
    # These also turn the output into logits. They are random and stay as they are, and with the
    # usual size no adapter could make any token much likelier than another.
    state["model.embed_tokens.weight"] *= 10
    model = Model(TINY, state)
    policy = Policy(model, rank=8)
    return Trainer(policy, Writer(model, 8000, 32, 64, 4), rate, tokens_at_once=200)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_it_learns_what_is_rewarded(dtype):
    """Write many even tokens. By chance, half of them are."""
    trainer, seen = small_trainer(dtype), []
    prompts = [p for p, _ in texts(6)]

    def questions(n):
        return prompts, lambda question, tokens: sum(t % 2 == 0 for t in tokens) / len(tokens)

    train(trainer, questions, 12, 8, lambda n, r: seen.append(r), most_tokens=8, report=8)
    assert abs(seen[0].reward - 0.5) < 0.12
    assert seen[-1].reward > 0.9
    assert max(r.mismatch for r in seen) < (1e-4 if dtype == torch.float32 else 0.05)
    assert all(r.tokens == 6 * 8 * 8 and not r.ended for r in seen)


def test_nothing_changes_if_all_answers_are_equally_good():
    trainer = small_trainer()
    prompts = [p for p, _ in texts(3)]
    before, name = [p.clone() for p in trainer.policy.parameters], trainer.writer.name
    answers = trainer.writer.write(prompts, 4, most_tokens=5)
    report = trainer.learn(prompts, answers, [1.0] * 12)
    assert report.answers_used == 0 and report.gradient is None and report.mismatch is None
    assert trainer.writer.name == name
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters, strict=True))


def test_an_update_does_not_depend_on_how_the_answers_are_divided():
    changes = []
    for most in (60, 10_000):
        trainer = small_trainer()
        trainer.tokens_at_once = most
        prompts = [p for p, _ in texts(3)]
        answers = trainer.writer.write(prompts, 4, most_tokens=9)
        trainer.learn(prompts, answers, [i % 3 == 0 for i in range(12)])
        changes.append([p.detach().clone() for p in trainer.policy.parameters])
    for a, b in zip(*changes, strict=True):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-3)


def test_an_unusable_gradient_is_thrown_away():
    """In float16 a gradient can overflow. Then the step is skipped and the next one is smaller."""
    trainer = small_trainer(torch.float16)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=2.0**40)
    prompts = [p for p, _ in texts(3)]
    before, name = [p.clone() for p in trainer.policy.parameters], trainer.writer.name
    answers = trainer.writer.write(prompts, 4, most_tokens=5)
    report = trainer.learn(prompts, answers, [i % 3 == 0 for i in range(12)])
    assert report.gradient is None and report.answers_used == 12
    assert trainer.writer.name == name and trainer.scaler.get_scale() < 2.0**40
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters, strict=True))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_an_update_follows_the_mean_over_the_answers_it_learns_from(dtype):
    """Twice, because what is left of the first gradient must not be in the second. Nothing is
    learned from the first question, whose answers are all equally good."""
    trainer = small_trainer(dtype, rate=1e-3)
    trainer.longest_step, policy, used = float("inf"), trainer.policy, []
    step = trainer.optimizer.step

    def watch(*args, **kwargs):
        used.append([p.grad.clone() for p in policy.parameters])
        return step(*args, **kwargs)

    trainer.optimizer.step = watch
    prompts, rewards = [p for p, _ in texts(3)], [1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1]
    for seed in range(2):
        # This model is so sure of itself that four answers would be the same. Then what they teach
        # adds up to nothing, and only rounding errors would be compared.
        answers = trainer.writer.write(
            prompts, 4, most_tokens=3 + 4 * seed, seed=seed, report=2, temperature=5.0
        )
        # In another order than the trainer has, which puts answers of similar length together.
        loss, tokens = 0.0, 0
        for a, better in zip(answers, advantages(rewards, 4).tolist(), strict=True):
            if a.question:
                loss = loss - better * policy.logprobs([(prompts[a.question], a.tokens)]).sum()
                tokens += len(a.tokens)
        expected = torch.autograd.grad(loss / tokens, policy.parameters)
        report = trainer.learn(prompts, answers, rewards)
        assert report.answers_used == 8 and report.mismatch < 0.05
        length = torch.cat([g.flatten() for g in expected]).norm().item()
        assert report.gradient == pytest.approx(length, rel=0.02)
        close = (
            {"atol": 1e-6, "rtol": 1e-3} if dtype == torch.float32 else {"atol": 0.02, "rtol": 0}
        )
        largest = max(g.abs().max() for g in expected)
        assert largest > 1e-3
        for mine, its in zip(used[seed], expected, strict=True):
            torch.testing.assert_close(mine / largest, its / largest, **close)


def test_answers_end_where_the_model_ends_them():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    writer, ends = Writer(model, 4000, 16, 64, 4), frozenset(range(10))
    answers = writer.write([p for p, _ in texts(4)], 8, most_tokens=10, stop_tokens=ends)
    assert {a.ended for a in answers} == {True, False}
    for a in answers:
        assert not ends & {*a.tokens[:-1]}
        assert a.ended == (a.tokens[-1] in ends)  # the end is a part of what it learns
        assert a.ended or len(a.tokens) == 10


def test_an_adapter_is_a_copy_of_what_was_learned():
    policy = Policy(Model(TINY, dict(hf_model(TINY).state_dict())))
    adapter = policy.adapter()
    before = {name: a.clone() for name, a in adapter.a.items()}
    with torch.no_grad():
        for p in policy.parameters:
            p += 1
    assert all(torch.equal(before[name], a) for name, a in adapter.a.items())
    assert not any(b.any() for b in adapter.b.values())


def test_what_was_replaced_has_to_be_brought_again():
    model = Model(TINY, dict(hf_model(TINY).state_dict()))
    writer = Writer(model, 800, 8, 32, 4)
    writer.use(Policy(model).adapter())
    writer.write([[1, 2, 3]], most_tokens=2)
    bank = writer.executor.worker.bank
    assert list(bank.places) == [writer.name]
    bank.replace({"another": Policy(model).adapter()})
    assert not bank.places
