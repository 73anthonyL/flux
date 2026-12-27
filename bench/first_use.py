"""What calibration hides: the cost of a new prompt length, and of waking an idle GPU.

calibrate.py repeats each step shape on a busy device and keeps the median. Real prompts nearly
all have different lengths, and the first one after a pause finds the device asleep. This times
the same kind of prompt step in all four situations.

    python bench/first_use.py --device mps --out results/m1_first_use.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from common import environment, load

from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.scheduler import Chunk, Request

BLOCK, BLOCKS = 16, 1024
WARM_UP = 64  # a length used only to keep the device awake


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--idle", type=float, default=0.25, help="seconds of rest")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    executor = TorchExecutor(load(args.model, args.device, torch.float16), BLOCKS, BLOCK)

    def step(length: int) -> float:
        cache = KVCache(BLOCKS, BLOCK, prefix_caching=False)
        request = Request(0, [1] * length, 1)
        cache.admit(0, request.tokens)
        cache.grow(0, length)
        start = time.perf_counter()
        executor.run([Chunk(request, 0, length)], cache)
        return time.perf_counter() - start

    for _ in range(5):
        step(WARM_UP)
    lengths = [n for n in range(96, 96 + 2 * args.repeats + 1) if n % BLOCK]
    random.Random(0).shuffle(lengths)
    times: dict[str, list[float]] = {}
    for i in range(args.repeats):
        idle = i % 2 == 1
        for _ in range(3):
            step(WARM_UP)
        for known in (False, True):  # the same length twice, so the two are comparable
            if idle:
                time.sleep(args.idle)
            else:
                step(WARM_UP)
            name = f"{'idle' if idle else 'busy'} device, {'known' if known else 'new'} length"
            times.setdefault(name, []).append(step(lengths[i]))

    for name, values in sorted(times.items()):
        low, median, high = 1e3 * np.percentile(values, [25, 50, 75])
        print(f"{name:28}{median:7.1f} ms   middle half {low:.1f} to {high:.1f}")
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment(args.device), "seconds": times}))


if __name__ == "__main__":
    main()
