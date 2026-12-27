"""Matrix products that give each token the same bits, whatever else is in the batch.

A library has several kernels for a product and picks one by the number of rows. They add up the
same numbers in different orders, so in float16 a token's result depends on how many other tokens
there are. That is enough to change an answer after a while. Thinking Machines Lab described this
in "Defeating Nondeterminism in LLM Inference" (2025), and wrote kernels of their own.

Here the library's kernels stay. From some number of rows on it always picks the same one. That
number is measured when starting, and smaller batches are filled up to it. Only sizes that were
tried are used later.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

STEP = 8
MOST = 512
"""Batches have a multiple of `STEP` rows, and at most this many."""
ENOUGH = 2**18
"""How many results to compare for each size."""


def sizes(least: int = STEP) -> range:
    return range(least, MOST + 1, STEP)


def least_rows(weight: Tensor, bias: Tensor | None = None) -> int:
    """From how many rows on each of them gets the same result, bit for bit.

    The sums are in float32 and only their results are rounded to float16. So another order of
    adding shows in about one of a thousand results, and it takes many of them to notice it.
    """
    count = MOST * -(-ENOUGH // (MOST * len(weight)))
    random = torch.Generator().manual_seed(0)
    rows = torch.randn((count, weight.shape[1]), generator=random).to(weight)
    expected = torch.cat([F.linear(x, weight, bias) for x in rows.split(MOST)])

    def steady(size: int) -> bool:
        needed = -(-ENOUGH // len(weight))
        for at in range(0, max(1, min(needed, count - size + 1)), size):
            # Three rows further on, so that each row also has another place in its batch.
            these = (torch.arange(at, at + size, device=weight.device) + 3) % count
            if not F.linear(rows[these], weight, bias).equal(expected[these]):
                return False
        return True

    if not steady(MOST):
        raise RuntimeError("the results of this library depend on a row's place in the batch")
    least = MOST
    for size in reversed(sizes()):
        if not steady(size):
            break
        least = size
    return least


class Invariant:
    def __init__(self) -> None:
        self.least: dict[torch.Size, int] = {}

    def __call__(self, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        if weight.shape not in self.least:  # the kernel depends on the shape, not on the numbers
            self.least[weight.shape] = least_rows(weight, bias)
        least = self.least[weight.shape]
        parts = []
        for part in x.split(MOST):
            size = max(least, -(-len(part) // STEP) * STEP)
            filled = F.pad(part, (0, 0, 0, size - len(part)))
            parts.append(F.linear(filled, weight, bias)[: len(part)])
        return torch.cat(parts) if len(parts) > 1 else parts[0]
