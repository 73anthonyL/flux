import random

import pytest

from flux.config import QWEN2_5_1_5B
from flux.cost_model import T4_GUESS, CostModel, StepShape
from flux.engine import Engine
from flux.executor import SimExecutor, rows
from flux.kv_cache import KVCache, block_key
from flux.scheduler import PENDING, Policy, Request, Scheduler, SchedulerConfig


def make(num_blocks=64, block_size=4, prefix_caching=True, **config) -> Scheduler:
    config = {"max_running": 8, "max_step_tokens": 16, "admission_reserve": 0.0, **config}
    return Scheduler(SchedulerConfig(**config), KVCache(num_blocks, block_size, prefix_caching))


def finish_step(scheduler: Scheduler, plan, token=7):
    sampled = {c.request.id: [token] * len(rows(c)) for c in plan if c.samples}
    scheduler.begin(plan)
    return scheduler.complete(plan, sampled, now=0.0)


def test_decodes_run_while_a_long_prompt_is_chunked():
    s = make()
    s.add(Request(1, [1, 2, 3], 10))
    finish_step(s, s.schedule())
    s.add(Request(2, list(range(40)), 1))
    counts = []
    while any(r.id == 2 for r in [*s.waiting, *s.running]):
        plan = s.schedule()
        assert plan[0].request.id == 1 and plan[0].count == 1
        counts.append(plan[1].count)
        finish_step(s, plan)
    assert counts == [15, 15, 10]


def test_prefill_first_stalls_decodes():
    s = make(policy=Policy.PREFILL_FIRST)
    s.add(Request(1, [1, 2, 3], 10))
    finish_step(s, s.schedule())
    s.add(Request(2, list(range(10)), 1))
    assert [c.request.id for c in s.schedule()] == [2]


def test_static_waits_for_the_whole_batch():
    s = make(policy=Policy.STATIC)
    s.add(Request(1, [1], 1))
    s.add(Request(2, [2], 3))
    finish_step(s, s.schedule())
    s.add(Request(3, [3], 1))
    for _ in range(2):
        plan = s.schedule()
        assert [c.request.id for c in plan] == [2]
        finish_step(s, plan)
    assert [c.request.id for c in s.schedule()] == [3]


def test_static_batch_fills_over_several_steps_then_closes():
    s = make(policy=Policy.STATIC)
    for i in range(3):
        s.add(Request(i, [i] * 10, 2))
    prefills = []
    for _ in range(3):  # 16 tokens per step fit one 10-token prompt at a time
        plan = s.schedule()
        prefills.append([c.request.id for c in plan])
        finish_step(s, plan)
    s.add(Request(9, [9], 1))
    assert prefills == [[0], [1], [2]]
    assert [c.request.id for c in s.schedule()] == [0, 1, 2]


def test_preempted_request_returns_at_once_if_another_holds_its_history():
    s = make(num_blocks=5)
    for i in (1, 2):  # same prompt, computed twice because neither could see the other's yet
        s.add(Request(i, [5] * 8, 4))
    finish_step(s, s.schedule())
    plan = s.schedule()  # each needs a third block and only one is left
    assert s.preemptions == 1
    assert [(c.request.id, c.start, c.count) for c in plan] == [(1, 8, 1), (2, 8, 1)]
    assert s.recomputed_tokens == 0


def test_cancelling_leaves_nothing_behind():
    s = make(num_blocks=6)
    a, b, c = (Request(i, [i] * 8, 12) for i in range(3))
    for request in (a, b, c):
        s.add(request)
    while not s.preemptions:
        finish_step(s, s.schedule())
    assert b in s.waiting and c in s.waiting  # one lost its memory, one never had any
    for request in (c, b, a):
        s.cancel(request)
    assert not s.has_work
    assert s.cache.allocator.num_free == 6
    assert not s.cache._keys


def test_newest_request_is_preempted_when_memory_runs_out():
    s = make(num_blocks=4, prefix_caching=False)
    s.add(Request(1, [1] * 7, 6))
    s.add(Request(2, [2] * 8, 6))
    while s.has_work:
        finish_step(s, s.schedule())
    assert s.preemptions >= 1
    assert s.recomputed_tokens > 0


def test_requests_that_can_still_be_in_time_go_first():
    s = make(num_blocks=400, max_running=1, max_step_tokens=512, first_token_target=2.0)
    s.add(Request(0, [1] * 5, 5))
    s.schedule()  # it takes the only place, so all others wait
    s.add(Request(1, [2] * 10, 5, arrival=1.0))  # late: has waited for 3 seconds
    s.add(Request(2, [3] * 900, 5, arrival=2.4))  # late: 1.6 seconds, and its prompt takes 0.9
    s.add(Request(3, [4] * 100, 5, arrival=2.6))
    s.add(Request(4, [5] * 100, 5, arrival=2.5))
    s.schedule(now=4.0, prompt_token_time=0.001)
    assert [r.id for r in s.waiting] == [4, 3, 1, 2]
    s.schedule(now=4.0, prompt_token_time=0.0001)  # a faster GPU can still make it for 2
    assert [r.id for r in s.waiting] == [2, 4, 3, 1]
    s.add(Request(5, [5] * 100, 5, arrival=31.5))
    s.schedule(now=32.0, prompt_token_time=0.001)  # 31 seconds are more than anyone should wait
    assert [r.id for r in s.waiting] == [1, 5, 2, 4, 3]


def test_a_preempted_request_goes_before_all_that_wait():
    s = make(num_blocks=8, max_step_tokens=64, admission_reserve=0, first_token_target=2.0)
    for i in range(2):
        s.add(Request(i, [i] * 12, 12))
    s.add(Request(2, [2] * 12, 5, arrival=1.0))
    for _ in range(12):
        finish_step(s, s.schedule(now=1.5))
        if s.preemptions:
            break
    s.add(Request(3, [3] * 12, 5, arrival=9.0))
    s._put_late_ones_last(now=9.0, prompt_token_time=0)  # late, but it has started already
    assert s.preemptions and [r.id for r in s.waiting] == [1, 3, 2]


def test_requests_wait_in_line_without_a_target():
    s = make(max_running=1, max_step_tokens=512)
    for i in range(4):
        s.add(Request(i, [i] * 5, 5, arrival=float(i)))
    s.schedule(now=100.0, prompt_token_time=1.0)
    assert [r.id for r in s.waiting] == [1, 2, 3]


def test_the_engine_measures_what_prompts_cost():
    cost = CostModel(QWEN2_5_1_5B, T4_GUESS)
    engine = Engine(SimExecutor(cost), KVCache(1000, 16), SchedulerConfig(max_step_tokens=512))
    engine.run([Request(0, [1] * 40, 30)])
    assert engine._prompt_token_time == 0  # there was no step full of prompts to learn from
    engine.run([Request(1, [9] * 600, 1)])
    first = cost.step_time(StepShape(0, 0, 0, ((512, 512),), 0)) / 512
    assert engine._prompt_token_time == pytest.approx(first)
    plan, given = engine.scheduler.schedule, []
    engine.scheduler.schedule = lambda *args: given.append(args) or plan(*args)
    engine.run([Request(i, [i] * 2000, 30) for i in range(2, 5)])
    assert given[-1][1] == engine._prompt_token_time
    typical = cost.step_time(StepShape(0, 0, 0, ((512, 1024),), 0)) / 512
    assert engine._prompt_token_time == pytest.approx(typical, rel=0.25)


def test_a_burst_makes_fewer_requests_late_with_a_target():
    def in_time(target: float | None) -> int:
        cost = CostModel(QWEN2_5_1_5B, T4_GUESS)
        config = SchedulerConfig(first_token_target=target)
        engine = Engine(SimExecutor(cost), KVCache(20_000, 16), config)
        burst = [Request(i, [i] * 3000, 20, arrival=0.0) for i in range(12)]
        later = [Request(20 + i, [20 + i] * 300, 20, arrival=0.4 * i) for i in range(20)]
        done = engine.run([*burst, *later]).requests
        assert len(done) == 32
        return sum(r.token_times[0] - r.arrival <= 2.0 for r in done)

    assert in_time(2.0) > in_time(None) + 5


def test_impossible_request_is_rejected_up_front():
    s = make(num_blocks=4)
    with pytest.raises(ValueError, match="never fit"):
        s.add(Request(1, [1] * 10, 8))
    s.add(Request(2, [1] * 10, 7))  # 16 KV entries: the last token is never fed back


def test_guesses_never_take_room_that_others_need():
    s = make(num_blocks=100, max_step_tokens=64, draft_tokens=8, draft_rows=12)
    for i in range(5):
        s.add(Request(i, [i, 1, 2, 3, 4, 5, 6, 7, 1, 2], 20))
    finish_step(s, s.schedule(), token=3)
    plan = s.schedule()
    assert [c.request.id for c in plan] == [0, 1, 2, 3, 4]
    assert sum(1 + len(c.draft) for c in plan) <= 12
    assert all(c.draft for c in plan)

    s = make(num_blocks=4, block_size=4, draft_tokens=8, prefix_caching=False)
    s.add(Request(1, [1, 2, 3, 1, 2], 7))
    s.add(Request(2, [9, 8, 7, 6], 3))  # needs the last free block for its next token
    finish_step(s, s.schedule(), token=3)
    plan = s.schedule()
    assert [len(c.draft) for c in plan] == [2, 0]  # only what fits in the blocks it already has
    assert s.preemptions == 0


def test_only_right_guesses_are_kept():
    s = make(draft_tokens=3)
    r = Request(1, [1, 2, 3, 4, 5, 6, 1, 2], 10)
    s.add(r)
    finish_step(s, s.schedule(), token=3)
    (chunk,) = s.schedule()
    assert chunk.draft == (4, 5, 6)
    s.begin([chunk])
    s.complete([chunk], {1: [4, 5, 9, 7]}, now=1.0)  # after 5 comes 9, so 7 answers a wrong 6
    assert r.output == [3, 4, 5, 9]
    assert r.num_computed == len(r.tokens) - 1
    assert (r.guessed_tokens, r.accepted_tokens) == (3, 2)


def test_a_request_can_do_without_guesses():
    s = make(draft_tokens=3)
    for i, guess_ahead in enumerate([True, False]):
        s.add(Request(i, [i, 1, 2, 3, 4, 5, 6, 1, 2], 10, guess_ahead=guess_ahead))
    finish_step(s, s.schedule(), token=3)
    assert [c.draft for c in s.schedule()] == [(4, 5, 6), ()]


def test_output_ends_at_a_stop_token_inside_the_guesses():
    s = make(draft_tokens=3)
    r = Request(1, [1, 2, 3, 4, 5, 6, 1, 2], 10, stop_tokens=frozenset([5]))
    s.add(r)
    finish_step(s, s.schedule(), token=3)
    plan = s.schedule()
    s.begin(plan)
    assert s.complete(plan, {1: [4, 5, 6, 1]}, now=1.0) == [r]
    assert r.output == [3, 4, 5]
    assert s.cache.allocator.num_free == s.cache.allocator.num_blocks


def test_overlap_plans_the_next_step_before_the_tokens_are_known():
    s = make(num_blocks=4, block_size=4, overlap=True)
    stops, runs_out = Request(1, [1, 2, 3], 9, stop_tokens=frozenset([7])), Request(2, [4, 5], 2)
    s.add(stops)
    s.add(runs_out)
    first = s.schedule()
    s.begin(first)
    assert stops.output == [] and stops.remaining == 1  # its next token exists but is not known
    second = s.schedule()
    assert [(c.request.id, c.start, c.count) for c in second] == [(1, 3, 1), (2, 2, 1)]

    assert s.complete(first, {1: [7], 2: [7]}, now=1.0) == [stops]
    s.begin(second)  # request 1 is part of it, but has already stopped
    assert s.cache.allocator.num_free == 4  # request 2 is on its last token and needs no memory
    assert s.schedule() == []
    assert s.complete(second, {1: [8], 2: [8]}, now=2.0) == [runs_out]
    assert (stops.output, runs_out.output) == ([7], [7, 8])


def test_a_request_can_be_cancelled_while_its_step_runs():
    s = make(overlap=True)
    gone, stays = Request(1, [1, 2], 9), Request(2, [3, 4], 9)
    s.add(gone)
    s.add(stays)
    first = s.schedule()
    s.begin(first)
    second = s.schedule()
    s.complete(first, {1: [5], 2: [5]}, now=1.0)
    s.begin(second)
    s.cancel(gone)
    assert [c.request.id for c in s.schedule()] == [2]
    assert s.complete(second, {1: [6], 2: [6]}, now=2.0) == []
    assert (gone.output, stays.output) == ([5], [5, 6])


def test_overlap_and_guessing_exclude_each_other():
    with pytest.raises(ValueError, match="guessing"):
        make(overlap=True, draft_tokens=4)


def test_simulated_steps_run_one_after_the_other():
    s = make()
    s.add(Request(1, [1, 2, 3], 9))
    executor = SimExecutor(CostModel(QWEN2_5_1_5B, T4_GUESS))
    plan = s.schedule()
    first, second = (executor.launch(plan, s.cache) for _ in range(2))
    first()
    alone = executor.now()
    second()
    assert alone > 0 and executor.now() == pytest.approx(2 * alone)


class SlowPlanner(SimExecutor):
    """A clock on which launching a step keeps the CPU busy for 2 seconds and the GPU for 3."""

    def __init__(self) -> None:
        super().__init__(None)

    def launch(self, plan, cache):
        self.clock += 2
        ready = self.busy_until = max(self.busy_until, self.clock) + 3
        tokens = {c.request.id: [5] for c in plan if c.samples}
        return lambda: self.wait_until(ready) or tokens


@pytest.mark.parametrize(("overlap", "gap"), [(False, 5), (True, 3)])
def test_overlap_hides_the_time_spent_launching(overlap, gap):
    engine = Engine(SlowPlanner(), KVCache(20, 4), SchedulerConfig(overlap=overlap))
    run = engine.run([Request(0, [1, 2, 3], 10)])
    times = run.requests[0].token_times
    assert [b - a for a, b in zip(times[1:], times[2:], strict=False)] == [gap] * 8
    assert [s.duration for s in run.steps][2:] == [gap] * 8
    assert not engine.has_work


class ScriptedExecutor(SimExecutor):
    """Every output is fixed in advance and repeats itself often, so many guesses are right."""

    def __init__(self, scripts: dict[int, list[int]]) -> None:
        super().__init__(CostModel(QWEN2_5_1_5B, T4_GUESS))
        self.scripts = scripts

    def launch(self, plan, cache):
        wait = super().launch(plan, cache)
        tokens = {
            c.request.id: [self.scripts[c.request.id][n - len(c.request.prompt)] for n in rows(c)]
            for c in plan
            if c.samples
        }
        return lambda: wait() and tokens


@pytest.mark.parametrize(("draft_tokens", "overlap"), [(0, False), (5, False), (0, True)])
@pytest.mark.parametrize("first_token_target", [None, 0.1])
@pytest.mark.parametrize("policy", list(Policy))
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_random_load_finishes_and_leaks_nothing(
    policy, prefix_caching, seed, draft_tokens, overlap, first_token_target, monkeypatch
):
    def checked_key(parent, tokens):
        assert PENDING not in tokens, "hashed a token before it was known"
        return block_key(parent, tokens)

    monkeypatch.setattr("flux.kv_cache.block_key", checked_key)
    rng = random.Random(seed)
    cache = KVCache(num_blocks=rng.randint(24, 60), block_size=4, prefix_caching=prefix_caching)
    config = SchedulerConfig(
        max_running=rng.randint(2, 12),
        max_step_tokens=rng.randint(12, 64),
        policy=policy,
        draft_tokens=draft_tokens,
        overlap=overlap,
        first_token_target=first_token_target,
    )
    prefixes = [[rng.randrange(50) for _ in range(rng.randint(0, 30))] for _ in range(3)]
    requests = [
        Request(
            id=i,
            prompt=rng.choice(prefixes) + [rng.randrange(50) for _ in range(rng.randint(1, 30))],
            max_new_tokens=rng.randint(1, 30),
            arrival=rng.random() * 3,
            stop_tokens=frozenset(rng.sample(range(50), rng.choice([0, 3]))),
        )
        for i in range(60)
    ]
    phrases = [[rng.randrange(50) for _ in range(rng.randint(3, 9))] for _ in range(4)]
    scripts = {r.id: sum((rng.choice(phrases) for _ in range(12)), []) for r in requests}
    engine = Engine(ScriptedExecutor(scripts), cache, config)
    schedule = engine.scheduler.schedule

    def checked_schedule(*args):
        # Between steps, only the newest running request may be part-way through its prompt.
        assert all(r.remaining == 1 for r in engine.scheduler.running[:-1])
        plan = schedule(*args)
        cache.allocator.check()
        assert all(c.count > 0 for c in plan)
        ids = [c.request.id for c in plan]
        assert len(ids) == len(set(ids))
        written: set[int] = set()
        for c in plan:
            table = cache.table(c.request.id)
            end = c.end + len(c.draft)
            assert not c.draft or len(c.request.output) + len(rows(c)) <= c.request.max_new_tokens
            assert c.start == c.request.num_computed and len(table) >= cache.blocks_for(end)
            targets = {table[p // 4] * 4 + p % 4 for p in range(c.start, end)}
            assert not targets & written, "two requests write the same slot"
            assert all(cache.allocator._ref[table[p // 4]] == 1 for p in range(c.start, end)), (
                "writing to a shared block"
            )
            written |= targets
        if policy is Policy.CHUNKED:
            assert sum(c.count + len(c.draft) for c in plan) <= config.max_step_tokens
        return plan

    engine.scheduler.schedule = checked_schedule
    run = engine.run(requests)
    assert sorted(r.id for r in run.requests) == list(range(60))
    for r in run.requests:
        expected = scripts[r.id][: r.max_new_tokens]
        stop = next((i + 1 for i, t in enumerate(expected) if t in r.stop_tokens), None)
        assert r.output == expected[:stop]
    accepted = sum(r.accepted_tokens for r in run.requests)
    assert 0 < accepted < sum(r.guessed_tokens for r in run.requests) or not draft_tokens
    assert all(r.token_times == sorted(r.token_times) for r in run.requests)
    assert cache.allocator.num_free == cache.allocator.num_blocks
    cache.allocator.check()
