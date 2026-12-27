"""What does it cost to serve many fine-tuned versions of a model at once?

    python bench/adapters.py --model DIR --device cuda --out results/t4_adapters.json

Decode steps for the same number of requests, in turn without adapters, with one adapter for all of
them, and with more and more different ones in the same batch. The alternative on one GPU is to go
through the versions one after the other, each with the change built into the weights so that it
costs nothing. That takes one step per version, so its time is measured as well: a step of the plain
model for the requests of one version, times the number of versions.

The adapters have random contents. They change every matrix that LoRA usually changes.

With `--hardware results/t4_run3/hardware.json` it predicts these times instead of measuring them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from capacity import step_models
from common import environment

from flux.adapters import Adapter, Bank, shapes
from flux.config import ModelConfig
from flux.cost_model import CostModel, StepShape
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Chunk, Request

BLOCK = 16


def random_adapter(model: Model, rank: int, seed: int) -> Adapter:
    adapter = Adapter(model.config, rank, model.dtype)
    g = torch.Generator().manual_seed(seed)
    for side, size in ((adapter.a, 0.01), (adapter.b, 0.001)):
        for w in side.values():
            w.copy_(size * torch.randn(w.shape, generator=g))
    return adapter


def steps(
    executor: TorchExecutor, names: list[str | None], context: int, count: int
) -> list[float]:
    """Seconds of each decode step, one request for each name."""
    cache = KVCache(executor.pool.all.shape[1] // BLOCK, BLOCK, prefix_caching=False)
    g, vocab = np.random.default_rng(0), executor.model.config.vocab_size
    requests = [
        Request(i, g.integers(vocab, size=context).tolist(), 10_000, adapter=name)
        for i, name in enumerate(names)
    ]
    for r in requests:
        assert cache.admit(r.id, r.tokens) is not None
        assert cache.grow(r.id, context + count + 1)
        executor.run([Chunk(r, 0, context)], cache)
        r.tokens.append(0)
    seconds = []
    for _ in range(count):
        began = executor.now()
        tokens = executor.run([Chunk(r, len(r.tokens) - 1, 1) for r in requests], cache)
        seconds.append(executor.now() - began)
        for r in requests:
            r.tokens += tokens[r.id]
    return seconds


LAUNCHES = 0.5
"""A guess: launching the changes takes half as long as launching everything else in a step."""


def predicted(args: argparse.Namespace) -> dict:
    config = ModelConfig.from_hf(args.model)
    plain = step_models(args.hardware)["roofline"]
    cost, hw = CostModel(config, plain.hardware), plain.hardware
    inputs_and_outputs = sum(
        len(outputs) * (inputs + sum(outputs)) for inputs, outputs in shapes(config).values()
    )
    numbers = config.num_layers * args.rank * inputs_and_outputs  # of one adapter in the bank

    def step(requests: int, versions: int = 0) -> float:
        history = args.context + args.steps // 2
        shape = StepShape(requests, history, requests * history, (), requests)
        change = max(
            2 * requests * versions * numbers / hw.compute, 2 * versions * numbers / hw.memory
        )
        launches = LAUNCHES * hw.step_overhead if versions else 0
        return cost.step_time(shape) + change + launches

    rows = [
        {
            "requests": requests,
            "versions": versions,
            "plain_step_s": step(requests),
            "mixed_step_s": step(requests, versions),
            "one_version_after_the_other_s": versions * step(requests // versions),
        }
        for requests in args.requests
        for versions in args.versions
        if versions <= requests
    ]
    return {
        "predicted": True,
        "hardware": str(args.hardware),
        "rank": args.rank,
        "bytes_of_an_adapter": 2 * numbers,
        "rows": rows,
    }


def show(row: dict) -> None:
    plain, mixed, in_turn = (1e3 * v for name, v in row.items() if name.endswith("_s"))
    print(
        f"{row['requests']} requests, {row['versions']} versions: {plain:.1f} ms without, "
        f"{mixed:.1f} ms mixed, {in_turn:.1f} ms in turn",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--requests", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--versions", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.hardware:
        result = predicted(args)
        for row in result["rows"]:
            show(row)
        args.out.write_text(json.dumps(result, indent=1))
        return

    model = Model.load(args.model, args.device, torch.float16)
    whole = sum(w.numel() * w.element_size() for w in {id(w): w for w in model.w.values()}.values())
    adapters = {
        f"v{i}": random_adapter(model, args.rank, i)
        for i in range(min(max(args.versions), max(args.requests)))
    }
    one = adapters["v0"]
    size = sum(w.numel() * w.element_size() for side in (one.a, one.b) for w in side.values())
    result = {
        "environment": environment(args.device),
        "model": args.model.name,
        "rank": args.rank,
        "bytes_of_the_model": whole,
        "bytes_of_an_adapter": size,
        "rows": [],
    }
    print(f"model {whole / 1e9:.2f} GB, adapter {size / 1e6:.0f} MB")
    blocks = max(args.requests) * -(-(args.context + args.steps + 1) // BLOCK)
    bank = Bank(model.config, adapters, len(adapters), model.embed)
    executor = TorchExecutor(model, blocks, BLOCK, bank=bank)
    pairs = [(n, v) for n in args.requests for v in args.versions if v <= n]
    # What each request of a batch wants. Several rows need the same steps of the plain model.
    batches = {("plain", n): [None] * n for n in args.requests}
    batches |= {("plain", n // v): [None] * (n // v) for n, v in pairs}
    batches |= {("mixed", n, v): [f"v{i % v}" for i in range(n)] for n, v in pairs}
    seconds: dict[tuple, list[float]] = {key: [] for key in batches}
    for _ in range(args.rounds):  # in turn, so that whatever slows the machine down slows down all
        for key, names in batches.items():
            seconds[key] += steps(executor, names, args.context, args.steps)[1:]
    medians = {key: float(np.median(times)) for key, times in seconds.items()}
    for n, v in pairs:
        row = {
            "requests": n,
            "versions": v,
            "plain_step_s": medians["plain", n],
            "mixed_step_s": medians["mixed", n, v],
            "one_version_after_the_other_s": v * medians["plain", n // v],
        }
        result["rows"].append(row)
        show(row)
    result["seconds"] = [{"batch": key, "seconds": times} for key, times in seconds.items()]
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
