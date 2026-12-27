"""One layer of decode attention: copying the history first, against reading it in place.

History lengths are drawn uniformly up to the longest one, as in a real batch. The floor is the
time to read the same KV entries exactly once at the memory's peak bandwidth.

    python bench/attention.py --model DIR --device cuda --out results/t4_attention.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from common import SMALL, compare, environment, load

from flux.config import ModelConfig
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import KVPool
from flux.paged_attention import DecodeAttention, GatherAttention, best_attention
from flux.scheduler import Chunk, Request

BLOCK = 16


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bandwidth", type=float, default=320e9, help="peak bytes/s")
    parser.add_argument("--max-entries", type=int, default=65_536)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    c = SMALL if args.model == "random-small" else ModelConfig.from_hf(args.model)
    c = ModelConfig(**{**c.__dict__, "num_layers": 1})

    device = torch.device(args.device)
    num_blocks = args.max_entries // BLOCK
    pool = KVPool(c, num_blocks, BLOCK, torch.float16, device)
    for tensor in (*pool.k, *pool.v):
        tensor.normal_()
    copying, kernel = GatherAttention(BLOCK), best_attention(c, BLOCK, device, torch.float16)
    if isinstance(kernel, GatherAttention):
        raise SystemExit("no in-place kernel for this device and model")
    g = torch.Generator().manual_seed(0)
    rows = []
    print(f"{'requests':>8}{'longest':>8}{'copying':>11}{'in place':>11}{'speedup':>9}", end="")
    print(f"{'floor':>9}{'GB/s':>7}{'max diff':>10}")
    for requests in (1, 4, 16, 64):
        for longest in (256, 1024, 2048):
            if requests * longest > args.max_entries:
                continue
            lengths = torch.randint(1, longest + 1, (requests,), generator=g)
            lengths[0] = longest
            table = torch.randperm(num_blocks, generator=g)[: requests * longest // BLOCK]
            q = torch.randn(
                (requests, c.num_kv_heads, c.queries_per_kv_head, c.head_dim), generator=g
            )
            inputs = (
                q.half().to(device),
                pool.k[0],
                pool.v[0],
                table.view(requests, -1).int().to(device),
                lengths.int().to(device),
            )
            slow, fast = compare(
                [lambda i=inputs: copying(*i), lambda i=inputs: kernel(*i)], args.device, calls=10
            )
            difference = (copying(*inputs) - kernel(*inputs)).abs().max().item()
            bytes_ = int(lengths.sum()) * c.kv_bytes_per_token()
            floor = bytes_ / args.bandwidth
            rows.append(
                {
                    "requests": requests,
                    "longest": longest,
                    "entries": int(lengths.sum()),
                    "copying_s": slow,
                    "in_place_s": fast,
                    "floor_s": floor,
                    "max_difference": difference,
                }
            )
            print(
                f"{requests:8}{longest:8}{1e6 * slow:9.0f}us{1e6 * fast:9.0f}us{slow / fast:8.1f}x"
                f"{1e6 * floor:7.0f}us{bytes_ / fast / 1e9:7.1f}{difference:10.4f}"
            )
    del pool, inputs
    steps = whole_steps(args, copying, kernel)
    args.out.parent.mkdir(exist_ok=True)
    result = {"environment": environment(args.device), "one_layer": rows, "whole_step": steps}
    args.out.write_text(json.dumps(result, indent=1))


def whole_steps(
    args: argparse.Namespace, copying: DecodeAttention, kernel: DecodeAttention
) -> list[dict]:
    """The same comparison through the full model, where attention is only part of the work."""
    model = load(args.model, args.device, torch.float16)
    num_blocks = args.max_entries // BLOCK
    executor = TorchExecutor(model, num_blocks, BLOCK, kernel)
    g = random.Random(0)
    rows = []
    print(
        f"\n{'requests':>8}{'longest':>8}{'copying':>11}{'in place':>11}{'speedup':>9}  whole step"
    )
    for requests in (1, 4, 16, 64):
        for longest in (256, 1024, 2048):
            if requests * longest > args.max_entries:
                continue
            cache = KVCache(num_blocks, BLOCK, prefix_caching=False)
            plan = []
            for i in range(requests):
                length = longest if i == 0 else g.randint(1, longest)
                request = Request(i, [1] * length, 1)
                if cache.admit(i, request.tokens) is None or not cache.grow(i, length):
                    raise MemoryError("shape does not fit in the KV pool")
                plan.append(Chunk(request, length - 1, 1))

            def run(attention: DecodeAttention, plan=plan, cache=cache) -> None:
                executor.decode_attention = attention
                executor.run(plan, cache)

            slow, fast = compare(
                [lambda: run(copying), lambda: run(kernel)], args.device, calls=2, rounds=7
            )
            rows.append(
                {"requests": requests, "longest": longest, "copying_s": slow, "in_place_s": fast}
            )
            print(
                f"{requests:8}{longest:8}{1e3 * slow:9.1f}ms{1e3 * fast:9.1f}ms{slow / fast:8.2f}x"
            )
    return rows


if __name__ == "__main__":
    main()
