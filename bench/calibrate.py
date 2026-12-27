"""Measure single steps, fit the cost model to some, and test it on the rest.

Four models are scored: the T4 datasheet peaks, the guess written down before any T4 was
measured, the roofline with rates measured separately and only its overheads fitted, and a
fitted three-parameter line that knows nothing about hardware. The last one is there to keep
the roofline honest.

    python bench/calibrate.py --model /path/to/Qwen2.5-1.5B-Instruct --device cuda \
        --out results/t4_hardware.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from common import device_rates, environment, load

from flux.cost_model import (
    T4_DATASHEET,
    T4_GUESS,
    CostModel,
    Hardware,
    LinearModel,
    StepShape,
    fit,
    relative_errors,
)
from flux.executor import TorchExecutor, step_shape
from flux.kv_cache import KVCache
from flux.paged_attention import GatherAttention
from flux.scheduler import Chunk, Request

BLOCK = 16


def shapes(max_context: int, max_tokens: int) -> list[tuple[int, int, int, int]]:
    """(decodes, their context, prompt tokens, prompt context) for each step to measure."""
    contexts = [c for c in (64, 256, 512, 1024, 2048) if c <= max_context]
    decode = [(b, c, 0, 0) for b in (1, 2, 4, 8, 16, 32, 64) for c in contexts]
    prompt = [(0, 0, n, c) for n in (32, 64, 128, 256, 512, 1024) for c in contexts if n <= c]
    mixed = [(b, 512, n, 1024) for b in (4, 16, 48) for n in (64, 256, 448)]
    every = decode + prompt + (mixed if max_context >= 1024 else [])
    return [s for s in every if s[0] * s[1] + s[3] <= max_tokens]


def plan_for(cache: KVCache, decodes: int, context: int, tokens: int, total: int) -> list[Chunk]:
    plan = []
    for i, (count, end) in enumerate([(1, context)] * decodes + [(tokens, total)] * bool(tokens)):
        request = Request(i, [1] * end, 1)
        if cache.admit(i, request.tokens) is None or not cache.grow(i, end):
            raise MemoryError("shape does not fit in the KV pool")
        plan.append(Chunk(request, end - count, count))
    return plan


def measure(
    executor: TorchExecutor, cache: KVCache, plan: list[Chunk], repeats: int
) -> tuple[float, float]:
    """Median step time, and the spread of the middle half relative to it."""
    for _ in range(2):
        executor.run(plan, cache)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        executor.run(plan, cache)
        times.append(time.perf_counter() - start)
    low, median, high = np.percentile(times, [25, 50, 75])
    return float(median), float((high - low) / median)


def score(
    name: str, model: CostModel | LinearModel, steps: list[StepShape], measured: list[float]
) -> dict:
    errors = relative_errors(model, steps, measured)
    result = {
        "median_abs_error": float(np.median(np.abs(errors))),
        "p90_abs_error": float(np.percentile(np.abs(errors), 90)),
        "mean_error": float(np.mean(errors)),
    }
    print(
        f"{name:32} median |error| {result['median_abs_error']:6.1%}   "
        f"p90 {result['p90_abs_error']:6.1%}   mean {result['mean_error']:+6.1%}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--attention", choices=["auto", "gather"], default="auto")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=65_536, help="KV pool size in tokens")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model = load(args.model, args.device, getattr(torch, args.dtype))
    num_blocks = args.max_tokens // BLOCK + 256
    attention = GatherAttention(BLOCK) if args.attention == "gather" else None
    executor = TorchExecutor(model, num_blocks, BLOCK, attention)
    in_place = not isinstance(executor.decode_attention, GatherAttention)
    print(f"decode attention: {type(executor.decode_attention).__name__}")

    todo = shapes(args.max_context, args.max_tokens)
    random.Random(0).shuffle(todo)  # so slow drift, such as heating, is not tied to shape
    steps, measured, spread = [], [], []
    for shape in todo:
        cache = KVCache(num_blocks, BLOCK, prefix_caching=False)
        plan = plan_for(cache, *shape)
        steps.append(step_shape(plan, BLOCK))
        median, noise = measure(executor, cache, plan, args.repeats)
        measured.append(median)
        spread.append(noise)

    held_out = len(todo) // 3
    test, train = slice(0, held_out), slice(held_out, None)
    compute, memory = device_rates(model.config, args.device)
    print(f"measured alone: {compute / 1e12:.2f} TFLOP/s, {memory / 1e9:.0f} GB/s")
    hardware = fit(model.config, compute, memory, steps[train], measured[train], in_place)
    fitted = CostModel(model.config, hardware, in_place)
    print(f"{len(steps) - held_out} shapes fitted, {held_out} held out\n")
    line = LinearModel(steps[train], measured[train])

    def preset(constants: Hardware) -> CostModel:
        return CostModel(model.config, constants, in_place)

    everything, unseen = (steps, measured), (steps[test], measured[test])
    scores = {
        name: score(name, model_, *data)
        for name, model_, data in [
            (
                "T4 datasheet, all shapes",
                CostModel(model.config, T4_DATASHEET, in_place),
                everything,
            ),
            ("T4 guess, all shapes", CostModel(model.config, T4_GUESS, in_place), everything),
            ("fitted, held-out shapes", fitted, unseen),
            ("linear, held-out shapes", line, unseen),
        ]
    }
    print(f"\nrun-to-run spread: median {np.median(spread):.1%}, worst {max(spread):.1%}")
    print(f"\n{hardware}\n\nworst shapes:")
    errors = relative_errors(fitted, steps, measured)
    for i in np.argsort(-np.abs(errors))[:6]:
        parts = fitted.breakdown(steps[i])
        print(
            f"  {errors[i]:+5.0%}  measured {1e3 * measured[i]:7.1f} ms  {steps[i]}  "
            f"mostly {max(parts, key=parts.get)}"
        )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "model": args.model,
                "dtype": args.dtype,
                "environment": environment(args.device),
                "in_place": in_place,
                "fit": asdict(hardware),
                "linear": line.weights.tolist(),
                "scores": scores,
                "steps": [
                    asdict(s) | {"measured": m, "spread": e, "held_out": i < held_out}
                    for i, (s, m, e) in enumerate(zip(steps, measured, spread, strict=True))
                ],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
