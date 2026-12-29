"""Attention for parts of prompts: the kernel for the tensor cores against PyTorch's, which copies.

    python bench/prompt_attention.py --model DIR --out results/t4_run11/prompt_attention.json

First one layer, for one part of a prompt and for several, with the error of both against float32.
Then whole steps with both. The versions take turns, so that a change of the clock hits all of them.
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
from flux.prompt_attention import (
    CUDA_SHAPES,
    CopyingAttention,
    PromptChunk,
    TensorCoreAttention,
    causal_mask,
)

BLOCK = 16
# For each part of a prompt its tokens, and how many of the same prompt come before them.
ONE = [[(n, behind)] for n in (1, 32, 64, 128, 256, 512) for behind in (0, 512, 1536, 3584)]
SEVERAL = [
    [(32, 2016), (480, 0)],  # the end of a long prompt, and the start of the next
    [(128, 1920), (384, 0)],
    [(256, 1792), (256, 0)],
    [(384, 1664), (128, 0)],
    [(480, 1536), (32, 0)],
    [(200, 312), (312, 0)],
    [(128, 0)] * 4,  # short prompts
    [(64, 0)] * 8,
    [(64, 1024)] * 4,  # new messages in chats whose history is in the cache
    [(128, 2048)] * 4,
    [(32, 512)] * 16,
]
LAYERS = 8  # with keys and values of their own, or all of them would stay in the cache of the GPU


class Fixed(TensorCoreAttention):
    def __init__(self, config: ModelConfig, shape: tuple[int, int]) -> None:
        super().__init__(config)
        self.only = shape

    def shape(self, *_) -> tuple[int, int]:
        return self.only


class Apart(TensorCoreAttention):
    """A launch for every chunk, in the shape that suits it."""

    def launches(self, chunks, *sizes) -> list[tuple]:
        launches = []
        for chunk in chunks:
            ((only,), *rest) = super().launches([chunk], *sizes)[0]
            only.row = chunk.begin - chunks[0].begin
            launches.append(((type(only) * 1)(only), *rest))
        return launches


def exact(q, keys, values, chunks) -> torch.Tensor:
    out = []
    for c in chunks:
        k, v = (gather(x, c.blocks, BLOCK)[:, None].float() for x in (keys, values))
        y = q[c.begin : c.end].float().permute(1, 2, 0, 3)
        mask = causal_mask(c.start, c.end - c.begin, k.shape[-2], y)
        scores = y @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 + mask
        out.append((scores.softmax(-1) @ v).permute(2, 0, 1, 3))
    return torch.cat(out)


def alone(config: ModelConfig, rounds: int) -> list[dict]:
    copying, kernel = CopyingAttention(), TensorCoreAttention(config)
    versions = {"copying": copying, "apart": Apart(config), "kernel": kernel}
    versions |= {f"{rows} x {warps}": Fixed(config, (rows, warps)) for rows, warps in CUDA_SHAPES}
    heads, sharing = config.num_kv_heads, config.queries_per_kv_head
    num_blocks = max(sum(-(-(n + b) // BLOCK) for n, b in parts) for parts in ONE + SEVERAL)
    shape = (num_blocks * BLOCK, heads, config.head_dim)
    pools = [[torch.randn(shape, device="cuda").half() for _ in "kv"] for _ in range(LAYERS)]
    order, rows = torch.randperm(num_blocks).int().cuda(), []
    for parts in ONE + SEVERAL:
        tokens = [n for n, _ in parts]
        needed = [-(-(n + behind) // BLOCK) for n, behind in parts]
        tables = order[: sum(needed)].split(needed)
        ends = [*itertools.accumulate(tokens)]
        chunks = [
            PromptChunk(end - n, end, table, behind)
            for end, table, (n, behind) in zip(ends, tables, parts, strict=True)
        ]
        q = torch.randn((ends[-1], heads, sharing, config.head_dim)).half().cuda()

        def layers(version, q=q, chunks=chunks) -> None:
            for keys, values in pools:
                version(q, keys, values, chunks, BLOCK)

        calls = [lambda v=v: layers(v) for v in versions.values()]
        times = [1e6 * t / LAYERS for t in compare(calls, "cuda", calls=2, rounds=rounds)]
        true = exact(q, *pools[0], chunks)
        errors = {
            n: float((v(q, *pools[0], chunks, BLOCK) - true).abs().max())
            for n, v in (("copying", copying), ("kernel", kernel))
        }
        us = dict(zip(versions, times, strict=True))
        chosen = kernel.shape(tokens, heads, sharing)
        rows.append({"tokens_behind": parts, "us": us, "error": errors, "shape": chosen})
        name = f"{len(parts)} x {parts[0]}" if len({*parts}) == 1 else " ".join(map(str, parts))
        print(
            f"{name:24} "
            + "  ".join(f"{n} {t:.0f}" for n, t in us.items())
            + f"  {chosen}  errors {errors['copying']:.1e} {errors['kernel']:.1e}",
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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.model, "cuda", torch.float16)
    result = {
        "alone": alone(model.config, args.rounds),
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
