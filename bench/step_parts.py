"""Where the time of a decode step goes: planning it, launching it, or waiting for the GPU.

The CPU launches GPU work without waiting for it. If it is still launching when the GPU has
nothing left to do, the wait at the end is short and the CPU is the limit. If the wait is long,
the GPU is.

    python bench/step_parts.py --model DIR --device cuda --out results/t4_step_parts.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from common import environment, load

from flux.executor import TorchExecutor, choose
from flux.kv_cache import KVCache
from flux.scheduler import Chunk, Request

BLOCK = 16
SHAPES = [(1, 256), (1, 2048), (4, 1024), (16, 256), (16, 1024), (64, 256), (64, 1024)]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(args.device)
    if sync is None:
        raise SystemExit("needs a GPU")
    model = load(args.model, args.device, torch.float16)
    num_blocks = max(requests * longest for requests, longest in SHAPES) // BLOCK
    executor = TorchExecutor(model, num_blocks, BLOCK)
    rows = []
    print(f"{'':12}{'plan':>9}{'launch':>9}{'wait':>9}{'total':>9}   ms, medians")
    for requests, longest in SHAPES:
        cache = KVCache(num_blocks, BLOCK, prefix_caching=False)
        plan = []
        for i in range(requests):
            request = Request(i, [1] * longest, 1)
            if cache.admit(i, request.tokens) is None or not cache.grow(i, longest):
                raise MemoryError("shape does not fit in the KV pool")
            plan.append(Chunk(request, longest - 1, 1))
        times = []
        for _ in range(args.steps + 3):
            sync()
            marks = [time.perf_counter()]
            batch = executor.build(plan, cache)
            marks.append(time.perf_counter())
            logits = model.forward(batch, executor.pool, executor.decode_attention)
            tokens = choose(logits, [c.request for c in plan])
            marks.append(time.perf_counter())
            tokens.tolist()
            marks.append(time.perf_counter())
            times.append([*np.diff(marks), marks[-1] - marks[0]])
        parts = np.median(times[3:], axis=0)  # the first steps are a warm-up
        names = ("plan_s", "launch_s", "wait_s", "total_s")
        row = {"requests": requests, "longest": longest, **dict(zip(names, parts, strict=True))}
        rows.append(row)
        print(f"{f'{requests} x {longest}':12}" + "".join(f"{1e3 * t:9.2f}" for t in parts))
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment(args.device), "steps": rows}))


if __name__ == "__main__":
    main()
