"""How much of paged attention is spent copying? The number a custom kernel has to beat.

For one layer, times the two halves of what flux does now, gathering a request's scattered
blocks into a contiguous tensor and running PyTorch attention on it. The last column is the
floor set by memory bandwidth: the time to read the same KV entries exactly once.

    python bench/attention.py --model DIR --device cuda --out results/t4_attention.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import SMALL, environment

from flux.config import ModelConfig
from flux.model import KVPool

BLOCK = 16


def timed(work: Callable[[], object], device: str, calls: int = 20, repeats: int = 7) -> float:
    """Median seconds per call. Calls are grouped so waiting for the device costs little."""
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
    times = []
    for _ in range(repeats + 1):
        sync()
        start = time.perf_counter()
        for _ in range(calls):
            work()
        sync()
        times.append((time.perf_counter() - start) / calls)
    return float(np.median(times[1:]))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small", help="only its config is read")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bandwidth", type=float, default=320e9, help="peak bytes/s")
    parser.add_argument("--max-entries", type=int, default=65_536)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    c = SMALL if args.model == "random-small" else ModelConfig.from_hf(args.model)
    c = ModelConfig(**{**c.__dict__, "num_layers": 1})

    num_blocks = args.max_entries // BLOCK
    pool = KVPool(c, num_blocks, BLOCK, torch.float16, torch.device(args.device))
    scattered = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(0))
    rows = []
    shapes = [(b, 1, n) for b in (1, 4, 16, 64) for n in (256, 1024, 2048)]
    shapes += [(1, q, n) for q in (128, 512) for n in (512, 2048, 8192)]
    print(f"{'requests':>8}{'queries':>8}{'context':>8}{'copy':>10}{'attention':>11}", end="")
    print(f"{'copy share':>12}{'one read':>10}{'now/floor':>11}")
    for batch, queries, context in shapes:
        if batch * context > args.max_entries:
            continue
        blocks = scattered[: batch * context // BLOCK].view(batch, -1).to(args.device)
        shape = (batch, c.num_kv_heads, c.queries_per_kv_head * queries, c.head_dim)
        q = torch.randn(shape, dtype=torch.float16, device=args.device)
        mask = torch.ones(batch, 1, shape[2], context, dtype=torch.bool, device=args.device)
        keys, values = pool.read(0, blocks)

        copy = timed(lambda blocks=blocks: pool.read(0, blocks), args.device)
        attend = timed(
            lambda q=q, k=keys, v=values, m=mask: F.scaled_dot_product_attention(
                q, k, v, attn_mask=m
            ),
            args.device,
        )
        floor = batch * context * c.kv_bytes_per_token() / args.bandwidth
        rows.append(
            {
                "requests": batch,
                "queries": queries,
                "context": context,
                "copy_s": copy,
                "attention_s": attend,
                "one_read_s": floor,
            }
        )
        print(
            f"{batch:8}{queries:8}{context:8}{1e6 * copy:8.0f}us{1e6 * attend:9.0f}us"
            f"{copy / (copy + attend):12.0%}{1e6 * floor:8.0f}us{(copy + attend) / floor:10.1f}x"
        )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(
        json.dumps({"environment": environment(args.device), "rows": rows}, indent=1)
    )


if __name__ == "__main__":
    main()
