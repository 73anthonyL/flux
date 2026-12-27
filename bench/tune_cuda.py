"""Choose the CUDA kernel's settings by measuring them all on the GPU in use.

groups         warps per thread block
ahead          loads each warp starts before it waits for the first
target_blocks  how many thread blocks to split the batch into; 1 never splits

The score of a setting is its time relative to the best setting for that shape, averaged over
the shapes, so 1.00 would be the best choice everywhere.

    python bench/tune_cuda.py --out results/t4_tuning.json
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from common import compare, environment

from flux.config import QWEN2_5_1_5B as CONFIG
from flux.paged_attention import CudaAttention, GatherAttention

BLOCK = 16
SLOTS = 65_536
SHAPES = [(1, 256), (1, 1024), (1, 2048), (4, 1024), (16, 1024), (64, 256), (64, 1024)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    pool = (SLOTS, CONFIG.num_kv_heads, CONFIG.head_dim)
    keys, values = (torch.randn(pool, dtype=torch.float16, device=device) for _ in range(2))

    grid = list(product((2, 4, 8), (1, 8), (1, 160, 320, 640, 1280)))
    kernels = [CudaAttention(CONFIG, BLOCK, *setting) for setting in grid]
    copying = GatherAttention(BLOCK)
    times = {}
    for requests, longest in SHAPES:
        lengths = torch.randint(1, longest + 1, (requests,), generator=g)
        lengths[0] = longest
        table = torch.randperm(SLOTS // BLOCK, generator=g)[: requests * longest // BLOCK]
        shape = (requests, CONFIG.num_kv_heads, CONFIG.queries_per_kv_head, CONFIG.head_dim)
        inputs = (
            torch.randn(shape, dtype=torch.float16, device=device),
            keys,
            values,
            table.view(requests, -1).int().to(device),
            lengths.int().to(device),
        )
        calls = [lambda k=k, i=inputs: k(*i) for k in (copying, *kernels)]
        times[requests, longest] = compare(calls, "cuda", calls=20)

    fastest = {shape: min(t[1:]) for shape, t in times.items()}
    print(f"{'':28}" + "".join(f"{f'{r}x{n}':>9}" for r, n in SHAPES) + "    score")
    print(f"{'copying, us':28}" + "".join(f"{1e6 * times[s][0]:9.0f}" for s in SHAPES))
    rows = []
    for i, setting in enumerate(grid, start=1):
        score = float(np.exp(np.mean([np.log(times[s][i] / fastest[s]) for s in SHAPES])))
        rows.append((score, setting, [times[s][i] for s in SHAPES]))
    for score, (groups, ahead, target), t in sorted(rows):
        name = f"groups {groups} ahead {ahead} target {target}"
        print(f"{name:28}" + "".join(f"{1e6 * x:9.0f}" for x in t) + f"{score:9.2f}")
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "environment": environment("cuda"),
                "shapes": SHAPES,
                "copying_s": [times[s][0] for s in SHAPES],
                "settings": [{"groups": a, "ahead": b, "target_blocks": c} for a, b, c in grid],
                "seconds": [[times[s][i + 1] for s in SHAPES] for i in range(len(grid))],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
