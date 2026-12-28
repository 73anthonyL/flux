"""Attention for parts of prompts: the kernel for the tensor cores against PyTorch's, which copies.

    python bench/prompt_attention.py --model DIR --out results/t4_prompt_attention.json

First one layer, for prompts of several lengths, with the error of both against float32. Then whole
steps with both. The versions take turns, so that a change of the clock hits all of them. With
--tune, every variant of the kernel takes part as well.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import compare, environment, load
from passes import variant, whole_steps

from flux.config import ModelConfig
from flux.paged_attention import gather
from flux.passes import Separate
from flux.prompt_attention import CUDA_WARPS, CopyingAttention, TensorCoreAttention, causal_mask

BLOCK = 16
TOKENS = (1, 8, 32, 64, 128, 256, 448, 512)
BEHIND = (0, 512, 1536, 3584)
TABLES = 8  # different histories in turn, or all of it would stay in the cache of the GPU


class Fixed(TensorCoreAttention):
    def __init__(self, config: ModelConfig, warps: int, **variant) -> None:
        super().__init__(config, **variant)
        self.only = warps

    def warps(self, *_) -> int:
        return self.only


def exact(q, keys, values, blocks, start: int) -> torch.Tensor:
    k, v = (gather(x, blocks, BLOCK)[:, None].float() for x in (keys, values))
    y = q.float().permute(1, 2, 0, 3)
    mask = causal_mask(start, len(q), k.shape[-2], y)
    scores = y @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 + mask
    return (scores.softmax(-1) @ v).permute(2, 0, 1, 3)


def variants(config: ModelConfig) -> dict[str, Fixed]:
    every = itertools.product((16, 32), (32, 64), (True, False), CUDA_WARPS)
    return {
        f"{rows} rows, tile {tile}, {'early' if early else 'late'}, {n} warps": Fixed(
            config, n, rows=rows, tile=tile, prefetch=early
        )
        for rows, tile, early, n in every
    }


def alone(config: ModelConfig, rounds: int, tune: bool) -> list[dict]:
    copying, kernel = CopyingAttention(), TensorCoreAttention(config)
    versions = {"copying": copying, "kernel": kernel}
    versions |= variants(config) if tune else {f"{n} warps": Fixed(config, n) for n in CUDA_WARPS}
    longest, heads = max(BEHIND) + max(TOKENS), config.num_kv_heads
    num_blocks = TABLES * -(-longest // BLOCK)
    keys, values = (
        torch.randn((num_blocks * BLOCK, heads, config.head_dim), device="cuda").half()
        for _ in "kv"
    )
    order, rows = torch.randperm(num_blocks).int().cuda().view(TABLES, -1), []
    for tokens, start in itertools.product(TOKENS, BEHIND):
        q = torch.randn((tokens, heads, config.queries_per_kv_head, config.head_dim)).half().cuda()
        tables = [t[: -(-(start + tokens) // BLOCK)] for t in order]

        def layer(version, q=q, tables=tables, start=start) -> None:
            for table in tables:
                version(q, keys, values, table, start, BLOCK)

        calls = [lambda v=v: layer(v) for v in versions.values()]
        times = [1e6 * t / TABLES for t in compare(calls, "cuda", calls=2, rounds=rounds)]
        true = exact(q, keys, values, tables[0], start)
        errors = {
            n: float((v(q, keys, values, tables[0], start, BLOCK) - true).abs().max())
            for n, v in (("copying", copying), ("kernel", kernel))
        }
        us = dict(zip(versions, times, strict=True))
        chosen = kernel.warps(tokens, heads, config.queries_per_kv_head)
        rows.append({"tokens": tokens, "behind": start, "us": us, "error": errors, "warps": chosen})
        best = sorted(us, key=us.get)[:3] if tune else us
        print(
            f"{tokens:4} behind {start:4}  copying {us['copying']:.0f}  kernel {us['kernel']:.0f}  "
            + "  ".join(f"{n} {us[n]:.0f}" for n in best)
            + f"  ({chosen})  errors {errors['copying']:.1e} {errors['kernel']:.1e}",
            flush=True,
        )
    return rows


def rate(config: ModelConfig) -> float:
    """Operations per second of a product that is as large as those of a prompt, for scale."""
    weight = torch.randn((config.intermediate_size, config.hidden_size), device="cuda").half()
    x = torch.randn((512, config.hidden_size), device="cuda").half()
    (seconds,) = compare([lambda: F.linear(x, weight)], "cuda", calls=20)
    return 2 * len(x) * weight.numel() / seconds


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.model, "cuda", torch.float16)
    result = {
        "alone": alone(model.config, args.rounds, args.tune),
        "product_flops": rate(model.config),
    }
    print(f"a matrix product: {result['product_flops'] / 1e12:.1f} TFLOP/s")
    before = variant(model, passes=Separate(), prompt_attention=CopyingAttention())
    versions = {
        "before": before,
        "fused": variant(model, prompt_attention=CopyingAttention()),
        "both": model,
    }
    result["steps"] = whole_steps(model, versions, args.rounds, reference="before")
    gain = [r["ms"]["before"] / r["ms"]["both"] for r in result["steps"] if r["tokens"]]
    print(f"steps with prompts are {min(gain):.2f} to {max(gain):.2f} times as fast, ", end="")
    print(f"median {np.median(gain):.2f}")
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result | {"environment": environment("cuda")}, indent=1))


if __name__ == "__main__":
    main()
