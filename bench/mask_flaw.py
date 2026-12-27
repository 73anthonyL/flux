"""Which numbers of queries get a wrong answer from PyTorch's attention, on an NVIDIA GPU?

    python bench/mask_flaw.py --out results/t4_mask_flaw.json

Up to version 2.13 its memory-efficient kernel has a shortcut for a single query. It is also taken
when a single query is left for the last block of 32, and then that one gets the mask of the first.
This needs heads that share their keys without a copy, as flux has them. PyTorch 2.14 is right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from common import environment
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

GROUPS, SHARING, DIM = 2, 6, 128  # like Qwen2.5-1.5B


def wrong_rows(queries: int, dtype: torch.dtype, shared: bool) -> list[int]:
    """The queries whose result is far from that of PyTorch's plain implementation."""
    draw = torch.Generator("cuda").manual_seed(queries)
    keys = -(-queries // 16) * 16
    q = torch.randn((GROUPS, SHARING, queries, DIM), generator=draw, device="cuda", dtype=dtype)
    k, v = torch.randn((2, GROUPS, 1, keys, DIM), generator=draw, device="cuda", dtype=dtype)
    k, v = (x.expand(-1, SHARING, -1, -1) for x in (k, v))
    if not shared:
        k, v = k.contiguous(), v.contiguous()
    mask = torch.full((queries, keys), float("-inf"), device="cuda", dtype=dtype).triu(1)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        found = scaled_dot_product_attention(q, k, v, attn_mask=mask).float()
    with sdpa_kernel(SDPBackend.MATH):
        expected = scaled_dot_product_attention(q.float(), k.float(), v.float(), mask.float())
    return ((found - expected).abs().amax((0, 1, 3)) > 0.1).nonzero()[:, 0].tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--most", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for dtype in (torch.float16, torch.float32):
        for shared in (True, False):
            wrong = {n: w for n in range(1, args.most + 1) if (w := wrong_rows(n, dtype, shared))}
            rows.append({"dtype": str(dtype), "heads_share_keys": shared, "wrong_rows": wrong})
            print(dtype, "shared" if shared else "copied", wrong, flush=True)
    args.out.parent.mkdir(exist_ok=True)
    result = {"environment": environment("cuda"), "most_queries": args.most, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
