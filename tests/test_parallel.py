"""One model split over several processes, here on the CPU, has to act like a whole one."""

import os
import random
import signal
import subprocess
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from test_model import TINY, hf_model

from flux import parallel
from flux.config import QWEN2_5_1_5B
from flux.cost_model import T4_GUESS, CostModel, StepShape
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache, MainMemory
from flux.model import Qwen2, divided
from flux.quantized import FourBit, quantize, restore
from flux.scheduler import Request, SchedulerConfig

SIZE = 4
BLOCKS = 24
SLOTS = 12
CONFIG = replace(TINY, num_heads=4, num_kv_heads=2, hidden_size=128, intermediate_size=192)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    hf_model(CONFIG).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def pair(saved):
    """An executor with a follower. The tests share it, so nothing may be left over from others."""
    lost = []
    model, others = parallel.load(saved, "cpu", torch.float32, 2, lost=lambda: lost.append(1))
    yield TorchExecutor(model, BLOCKS, SIZE, num_slots=SLOTS, others=others)
    others.close()
    assert not lost and not dist.is_initialized()


def requests(seed: int) -> list[Request]:
    """Prompts that share their beginnings and repeat themselves, so that everything happens."""
    rng = random.Random(seed)
    starts = [[rng.randrange(CONFIG.vocab_size) for _ in range(20)] for _ in range(3)]
    return [
        Request(
            i,
            (rng.choice(starts)[: rng.randrange(4, 20)] + [rng.randrange(9)] * 3) * 2,
            rng.randrange(1, 14),
            temperature=0.0 if i % 2 else 0.8,
            seed=i,
        )
        for i in range(14)
    ]


def serve(executor: TorchExecutor, seed: int, **settings):
    cache = KVCache(BLOCKS, SIZE, main_memory=MainMemory(SLOTS))
    config = SchedulerConfig(max_running=6, max_step_tokens=32, admission_reserve=0, **settings)
    run = Engine(executor, cache, config).run(requests(seed))
    return {r.id: r.output for r in run.requests}, run, cache


@pytest.mark.parametrize("settings", [{}, {"overlap": True}, {"draft_tokens": 3}])
@pytest.mark.parametrize("seed", range(3))
def test_two_shares_answer_like_the_whole(saved, pair, seed, settings):
    whole = TorchExecutor(Qwen2.load(saved, "cpu", torch.float32), BLOCKS, SIZE, num_slots=SLOTS)
    expected, _, _ = serve(whole, seed, **settings)
    actual, run, cache = serve(pair, seed, **settings)
    assert actual == expected and len(actual) == 14
    assert run.evictions > 0 and cache.main_memory.loaded > 0
    if "draft_tokens" in settings:
        assert sum(r.accepted_tokens for r in run.requests) > 0


def test_logits_are_those_of_the_whole(saved, pair):
    whole = TorchExecutor(Qwen2.load(saved, "cpu", torch.float32), BLOCKS, SIZE)
    prompt = list(range(30))
    logits = []
    for executor in (whole, pair):
        cache, seen = KVCache(BLOCKS, SIZE), []
        run = executor.worker.run
        executor.worker.run = lambda *x, run=run, seen=seen: seen.append(run(*x)) or seen[-1]
        Engine(executor, cache, SchedulerConfig(max_running=4, max_step_tokens=16)).run(
            [Request(0, prompt, 6)]
        )
        executor.worker.run = run
        logits.append(torch.cat(seen))
    assert logits[0].shape == (6, CONFIG.vocab_size)
    torch.testing.assert_close(*logits, atol=2e-5, rtol=2e-5)


def test_a_share_is_half_of_every_layer(saved):
    whole = Qwen2.load(saved, "cpu", torch.float32)
    shares = [Qwen2.load(saved, "cpu", torch.float32, rank=r, gpus=2) for r in range(2)]
    halved = 0
    for name, weight in whole.w.items():
        parts = [share.w[name] for share in shares]
        if divided(name) is None:
            assert all(part.equal(weight) for part in parts)
        else:
            assert torch.cat(parts, dim=divided(name)).equal(weight)
            assert len({part.shape for part in parts}) == 1
            halved += weight.ndim == 2
    assert halved == 7 * CONFIG.num_layers
    for share in shares:
        assert 2 * share.config.block_params == CONFIG.block_params
        assert 2 * share.config.kv_bytes_per_token() == CONFIG.kv_bytes_per_token()


def test_shares_of_a_rounded_matrix_are_the_same_numbers(saved, tmp_path):
    from safetensors.torch import load_file, save_file

    weights = load_file(saved / "model.safetensors")
    rounded = {name: quantize(w) for name, w in weights.items() if w.ndim == 2}
    kept = {name: w for name, w in weights.items() if name not in rounded}
    words = {f"{name}.words": w.words for name, w in rounded.items()}
    lines = {f"{name}.lines": w.lines for name, w in rounded.items()}
    save_file(kept | words | lines, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text((saved / "config.json").read_text())
    for path, bits in ((tmp_path, 16), (saved, 4)):  # rounded before, and while loading
        shares = [Qwen2.load(path, "cpu", torch.float32, bits, rank=r, gpus=2) for r in range(2)]
        for name, weight in rounded.items():
            parts = [share.w[name] for share in shares]
            assert all(isinstance(part, FourBit) for part in parts)
            joined = [restore(part) for part in parts]
            joined = joined[0] if divided(name) is None else torch.cat(joined, dim=divided(name))
            assert joined.equal(restore(weight))


def test_what_cannot_be_split_is_refused(saved):
    with pytest.raises(ValueError, match="num_heads is 12, which cannot be divided by 5"):
        QWEN2_5_1_5B.split(5)
    with pytest.raises(ValueError, match="num_kv_heads is 2, which cannot be divided by 4"):
        QWEN2_5_1_5B.split(4)
    with pytest.raises(ValueError, match="not over mps"):
        parallel.load(saved, "mps", torch.float16, 2)
    with pytest.raises(ValueError, match="cannot be recorded"):
        TorchExecutor(None, 8, SIZE, record=lambda work: work, others=object())


def test_the_cost_of_a_split_step():
    hardware = replace(T4_GUESS, sum_overhead=1e-4, sum_rate=1e9)
    step = StepShape(4, 256, 1000, ((60, 128),), 4)
    whole = CostModel(QWEN2_5_1_5B, hardware).breakdown(step)
    half = CostModel(QWEN2_5_1_5B.split(2), hardware).breakdown(step)
    for part in ("blocks", "decode_attention", "chunk_attention"):
        assert half[part] == pytest.approx(whole[part] / 2)
    assert half["head"] == whole["head"] and "sums" not in whole
    assert half["sums"] == pytest.approx(56 * (1e-4 + 64 * 1536 * 2 / 1e9))


def children(pid: int) -> list[int]:
    found = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    return [int(line) for line in found.split()]


def memory(pid: int) -> int:
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True).stdout)


def running(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return state.stdout.strip()[:1] not in ("", "Z")


@pytest.mark.parametrize("victim", ["leader", "follower"])
def test_if_one_process_dies_all_do(tmp_path, victim):
    """So that a router sees that the server is gone, and no process keeps a GPU's memory."""
    pytest.importorskip("tokenizers")
    from test_fleet import ask, free_port, start, wait_for
    from test_server import VOCAB, byte_tokenizer

    hf_model(replace(CONFIG, vocab_size=VOCAB)).save_pretrained(tmp_path)
    byte_tokenizer().save(str(tmp_path / "tokenizer.json"))
    port = free_port()
    options = ["--model", str(tmp_path), "--device", "cpu", "--kv-gb", "0.01", "--gpus", "2"]
    leader = start("flux.server", port, *options)
    try:

        def up() -> bool:
            assert leader.poll() is None
            try:
                return ask(port, "/health")[0] == 200
            except OSError:
                return False

        wait_for(up)
        body = {"prompt": [1, 2, 3], "max_tokens": 5, "temperature": 0}
        assert ask(port, "/v1/completions", body)[0] == 200
        processes = [leader.pid, *children(leader.pid)]
        follower = max(processes[1:], key=memory)  # the others are Python's helpers
        os.kill(leader.pid if victim == "leader" else follower, signal.SIGKILL)
        leader.wait(20)
        wait_for(lambda: not any(running(pid) for pid in processes), 20)
    finally:
        leader.kill()
        leader.wait()
