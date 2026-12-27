"""The second level of the prefix cache: what is copied, when, and that nobody notices."""

import random
from dataclasses import replace

import pytest
import torch
from test_model import TINY, hf_model

from flux.config import QWEN2_5_1_5B
from flux.cost_model import T4_GUESS, CostModel
from flux.engine import Engine
from flux.executor import Executor, SimExecutor, TorchExecutor
from flux.kv_cache import KVCache, MainMemory
from flux.model import KVPool, Model
from flux.scheduler import Request, SchedulerConfig
from flux.worker import AT_ONCE, Slots

SIZE = 4


class Ledger(Executor):
    """Computes nothing, but knows which tokens every block and every slot was written for."""

    def __init__(self) -> None:
        self.blocks: dict[int, list] = {}
        self.slots: dict[int, list] = {}
        self.clock = 0.0

    def now(self) -> float:
        return self.clock

    def wait_until(self, when: float) -> None:
        self.clock = max(self.clock, when)

    def launch(self, plan, cache):
        self.clock += 1
        cache.main_memory.check()
        saves, loads = cache.main_memory.take()
        self.slots |= {slot: list(self.blocks[block]) for slot, block in saves.items()}
        self.blocks |= {block: list(self.slots[slot]) for block, slot in loads.items()}
        cache.allocator.check()
        for c in plan:
            table = cache.table(c.request.id)
            for at in range(c.end):
                block, offset = table[at // SIZE], at % SIZE
                history = tuple(c.request.tokens[: at + 1])
                if at >= c.start:
                    kept = self.blocks.get(block, [])[:offset]
                    self.blocks[block] = [*kept, history]
                assert self.blocks[block][offset] == history, (c.request.id, at)
        tokens = {c.request.id: [sum(c.request.tokens) % 5] for c in plan if c.samples}
        return lambda: tokens


@pytest.mark.parametrize("slots", [1, 3, 8, 200])
@pytest.mark.parametrize("seed", range(6))
def test_every_step_finds_the_right_entries(seed, slots):
    rng = random.Random(seed)
    starts = [[rng.randrange(5) for _ in range(rng.randrange(4, 40))] for _ in range(5)]
    requests = [
        Request(
            i,
            rng.choice(starts)[: rng.randrange(1, 40)] + [rng.randrange(5)] * rng.randrange(1, 9),
            rng.randrange(1, 14),
            arrival=rng.randrange(60),
        )
        for i in range(60)
    ]
    cache = KVCache(18, SIZE, main_memory=MainMemory(slots))
    config = SchedulerConfig(max_running=4, max_step_tokens=16)
    run = Engine(Ledger(), cache, config).run(requests)
    assert len(run.requests) == 60 and run.evictions > 0
    assert cache.main_memory.saved > 0
    if slots >= 8:
        assert cache.main_memory.loaded > 0
    assert cache.allocator.num_free == 18


DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal"),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
    ),
]


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_a_real_model_answers_the_same(device, overlap):
    dtype = torch.float32 if device == "cpu" else torch.float16
    weights = {k: v.to(device, dtype) for k, v in hf_model(TINY).state_dict().items()}
    model = Model(TINY, weights)
    g = torch.Generator().manual_seed(4)
    chats = torch.randint(97, (6, 50), generator=g).tolist()

    def outputs(blocks: int, slots: int) -> tuple[list[list[int]], KVCache]:
        memory = MainMemory(slots) if slots else None
        cache = KVCache(blocks, SIZE, main_memory=memory)
        executor = TorchExecutor(model, blocks, SIZE, num_slots=slots)
        engine = Engine(executor, cache, SchedulerConfig(max_running=2, overlap=overlap))
        found = []
        for turn in range(3):  # everybody comes back twice, with a longer prompt
            texts = [chat[: 20 + 15 * turn] for chat in chats]
            run = engine.run([Request(10 * turn + i, t, 4) for i, t in enumerate(texts)])
            found += [r.output for r in sorted(run.requests, key=lambda r: r.id)]
        return found, cache

    everything_fits, _ = outputs(400, 0)
    found, cache = outputs(30, 100)
    assert cache.main_memory.loaded > 20
    # In float16 a prompt that is computed in other pieces may round a near tie the other way.
    same = sum(map(list.__eq__, found, everything_fits))
    assert same == 18 if device == "cpu" else same >= 16


@pytest.mark.parametrize("count", [1, AT_ONCE, 2 * AT_ONCE + 5])
def test_copies_are_made_in_pieces(count, monkeypatch):
    pool = KVPool(TINY, 200, SIZE, torch.float32, torch.device("cpu"))
    pool.all.normal_()
    slots, before, rng = Slots(pool, 200), pool.all.clone(), random.Random(0)
    saved, kept, filled = (rng.sample(range(200), count) for _ in range(3))
    pieces, copy = [], slots._copy
    monkeypatch.setattr(slots, "_copy", lambda *a: pieces.append([len(x) for x in a]) or copy(*a))
    slots.copy(dict(zip(kept, saved, strict=True)), dict(zip(filled, kept, strict=True)))
    assert max(map(max, pieces)) <= AT_ONCE and sum(map(sum, pieces)) == 2 * count
    # What a load brings is what the save before it took, although the blocks overlap.
    expected = before.unflatten(1, (200, SIZE)).clone()
    expected[:, filled] = before.unflatten(1, (200, SIZE))[:, saved]
    assert pool.all.equal(expected.flatten(1, 2))


def test_a_returning_prompt_comes_back_from_main_memory():
    cache = KVCache(8, SIZE, main_memory=MainMemory(8))
    prompt, other = list(range(17)), list(range(100, 133))
    assert cache.admit(1, prompt) == 0 and cache.grow(1, 17)
    cache.commit(1, prompt, 17)
    table = list(cache.table(1))
    cache.release(1)
    assert cache.admit(2, other[:29]) == 0 and cache.grow(2, 29)  # takes all eight blocks
    saves, loads = cache.main_memory.take()
    assert sorted(saves.values()) == sorted(table[:4]) and not loads
    cache.release(2)
    assert cache.admit(3, prompt) == 16  # one token is always computed
    assert cache.tokens_to_copy == 4 * SIZE
    saves, loads = cache.main_memory.take()
    assert list(loads) == cache.table(3)[:4] and not saves
    assert cache.admit(4, prompt) == 16 and cache.table(4)[:4] == cache.table(3)[:4]
    assert cache.tokens_to_copy == 0  # the copy on the GPU is shared
    cache.main_memory.check()


def test_a_slot_that_will_be_loaded_from_is_not_given_away():
    memory = MainMemory(2)
    memory.save(b"a", 0)
    memory.save(b"b", 1)
    memory.take()
    memory.pin([b"a", b"b"])
    memory.load(b"a", 5)
    memory.save(b"c", 6)  # there is no room, so it is lost
    assert b"c" not in memory and not memory.saves
    memory.save(b"a", 5)  # evicted again before it arrived
    assert not memory.loads and not memory.saves
    memory.check()
    memory.take()
    memory.save(b"c", 6)
    assert b"c" in memory and b"a" in memory and b"b" not in memory  # `b` is the oldest now


def test_the_simulator_charges_for_copies():
    old, new = [list(range(k, k + 2000)) for k in (0, 5000)]

    def third_step(slots: int, link: float) -> tuple[float, int]:
        """The old prompt again, after the new one took its place: seconds and tokens copied."""
        memory = MainMemory(slots) if slots else None
        executor = SimExecutor(CostModel(QWEN2_5_1_5B, replace(T4_GUESS, link=link)))
        config = SchedulerConfig(max_step_tokens=4096)
        engine = Engine(executor, KVCache(150, 16, main_memory=memory), config)
        steps = engine.run([Request(i, p, 1) for i, p in enumerate((old, new, old))]).steps
        assert len(steps) == 3
        if memory:
            assert sum(s.shape.copied for s in steps) == 16 * (memory.saved + memory.loaded)
        return steps[2].duration, steps[2].shape.copied

    computed, nothing = third_step(0, 12e9)
    fetched, copied = third_step(200, 12e9)
    free, _ = third_step(200, float("inf"))
    assert nothing == 0 and copied >= 124 * 16  # and what had to make room
    assert fetched - free == pytest.approx(copied * QWEN2_5_1_5B.kv_bytes_per_token() / 12e9)
    assert fetched < computed / 5
