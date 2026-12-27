"""Recorded decode steps must do what the steps they replace would have done.

On a CPU, "recording" keeps the function and calls it again. That covers how steps are padded and
how their inputs get to the recorded place. Real graphs need an NVIDIA GPU.
"""

from dataclasses import replace

import pytest
import torch
from test_model import TINY, hf_model, prompts

from flux.engine import Engine
from flux.executor import TorchExecutor, upload
from flux.graphs import ROWS, WIDTHS, CudaRecorder, DecodeGraphs
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Request, SchedulerConfig

SIZE = 4
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


class Recorder:
    """Counts how often each recorded step is repeated."""

    def __init__(self, device: str) -> None:
        self.record = CudaRecorder() if device == "cuda" else lambda work: work
        self.repeated: list[int] = []

    def __call__(self, work):
        replay, place = self.record(work), len(self.repeated)
        self.repeated.append(0)

        def counted() -> None:
            self.repeated[place] += 1
            replay()

        return counted


@pytest.fixture(scope="module", params=DEVICES)
def model(request):
    weights = dict(hf_model(TINY).state_dict())
    return Model(TINY, {k: v.to(request.param) for k, v in weights.items()})


def serve(model: Model, num_blocks: int, record, requests: list[Request], **config):
    config = {"max_running": 16, "max_step_tokens": 64, "admission_reserve": 0, **config}
    executor = TorchExecutor(model, num_blocks, SIZE, record=record)
    engine = Engine(executor, KVCache(num_blocks, SIZE), SchedulerConfig(**config))
    return engine.run(requests), executor


@pytest.mark.parametrize("num_blocks", [200, 40])
@pytest.mark.parametrize("config", [{}, {"draft_tokens": 4}, {"overlap": True}], ids=str)
def test_recorded_steps_never_change_the_output(model, num_blocks, config):
    settings = [{}, {"temperature": 0.7, "seed": 3}, {"stop_tokens": frozenset(range(12))}]
    outputs, recorder = [], Recorder(model.device.type)
    for record in (None, recorder):
        requests = [
            Request(i, t * (1 + i % 2), 40, **settings[i % 3]) for i, t in enumerate(prompts(12))
        ]
        run, executor = serve(model, num_blocks, record, requests, **config)
        outputs.append({r.id: r.output for r in run.requests})
        without_chunks = sum(not step.shape.chunks for step in run.steps)
    assert outputs[0] == outputs[1]
    assert sum(recorder.repeated) == without_chunks > 20
    assert len(recorder.repeated) == len(executor.graphs.steps) > 2
    if num_blocks == 40:
        assert run.preemptions > 0


def test_padding_leaves_all_other_memory_alone(model):
    pools = []
    for record in (None, Recorder(model.device.type)):
        requests = [Request(i, t, 20) for i, t in enumerate(prompts(5))]  # 5 rows are padded to 8
        _, executor = serve(model, 100, record, requests)
        pools.append([x[: 100 * SIZE] for x in executor.pool.k + executor.pool.v])
    assert executor.pool.k[0].shape[0] == 101 * SIZE
    for before, after in zip(*pools, strict=True):
        torch.testing.assert_close(before, after)


def test_steps_get_the_smallest_shape_that_holds_them(model):
    executor = TorchExecutor(model, 10, SIZE, record=lambda work: work)
    shape = executor.graphs.shape
    assert shape(1, 1) == (1, 256 // SIZE)
    assert shape(5, 256 // SIZE) == (8, 256 // SIZE)
    assert shape(64, 256 // SIZE + 1) == (64, 512 // SIZE)
    assert shape(65, 1) is None and shape(1, 4096 // SIZE + 1) is None


def test_everything_can_be_recorded_in_advance(model):
    recorder = Recorder(model.device.type)
    executor = TorchExecutor(model, 10, SIZE, record=recorder)
    executor.record_all(most_rows=5)
    assert set(executor.graphs.steps) == {(n, w // SIZE) for n in ROWS[:4] for w in WIDTHS}
    assert all(not x[: 10 * SIZE].any() for x in executor.pool.k)  # only the spare block was used


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.parametrize("rows, tokens", [(1, 256), (4, 1024), (16, 256), (64, 512)])
def test_a_graph_computes_exactly_what_it_recorded(rows, tokens):
    """With the in-place kernel and float16, on a shape that needs no padding."""
    config = replace(TINY, hidden_size=256, num_heads=4, num_kv_heads=2)
    weights = dict(hf_model(config).state_dict())
    model = Model(config, {k: v.to("cuda", torch.float16) for k, v in weights.items()})
    blocks = rows * tokens // 16
    executor = TorchExecutor(model, blocks, 16, record=CudaRecorder())
    assert type(executor.decode_attention).__name__ == "CudaAttention"
    for x in executor.pool.k + executor.pool.v:
        x.normal_()
    before = [x.clone() for x in executor.pool.k + executor.pool.v]
    table = torch.arange(blocks).view(rows, -1).tolist()
    where = [tokens - 1] * rows, [row[-1] * 16 + 15 for row in table]

    def send(values: list[int]) -> torch.Tensor:
        return upload(values, torch.int32, model.device)

    direct = DecodeGraphs(model, executor.pool, blocks, executor.decode_attention, lambda w: w)
    for step in range(3):  # recorded in the first, repeated in the others
        ids = [(7 * i + step) % config.vocab_size for i in range(rows)]
        found = executor.graphs.run(ids, *where, table, send).clone()
        for x, old in zip(executor.pool.k + executor.pool.v, before, strict=True):
            x.copy_(old)
        assert torch.equal(found, direct.run(ids, *where, table, send))
