"""What a layer does between its matrix products: rotate, store the KV entries, and activate.

`Separate` does it with PyTorch's operations and runs anywhere. `Fused` does the same in one kernel
each on NVIDIA GPUs, with the same bits as a result, see passes.cu.
"""

from __future__ import annotations

import ctypes
import shutil
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .nvcc import build, pointer


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the pairs (a, b) = (x[i], x[i + d/2]) by a position-dependent angle.

    That is (a cos - b sin, b cos + a sin). Rolling by d/2 turns (a, b) into (b, a), and the minus
    sign is already in `sin`, so three operations are enough.
    """
    return torch.addcmul(x * cos, x.roll(x.shape[-1] // 2, dims=-1), sin)


class Passes(Protocol):
    def rotate_and_store(
        self,
        qk: Tensor,
        v: Tensor,
        cos: Tensor,
        sin: Tensor,
        slots: Tensor,
        keys: Tensor,
        values: Tensor,
    ) -> Tensor:
        """Rotate queries and keys, [tokens, heads, dim] with the queries first, and store the keys
        and values in the given slots of the pool. Returns the queries."""

    def gated(self, both: Tensor) -> Tensor:
        """silu(gate) * up, where each row has all gates first."""


class Separate:
    def rotate_and_store(
        self,
        qk: Tensor,
        v: Tensor,
        cos: Tensor,
        sin: Tensor,
        slots: Tensor,
        keys: Tensor,
        values: Tensor,
    ) -> Tensor:
        kv_heads = v.shape[1]
        q, k = rotate(qk, cos, sin).split([qk.shape[1] - kv_heads, kv_heads], dim=1)
        keys.index_copy_(0, slots, k)
        values.index_copy_(0, slots, v)
        return q

    def gated(self, both: Tensor) -> Tensor:
        gate, up = both.chunk(2, dim=-1)
        return F.silu(gate) * up


CUDA_GROUPS, CUDA_ROUNDS = 4, 2


class Fused:
    def __init__(self, groups: int = CUDA_GROUPS, rounds: int = CUDA_ROUNDS) -> None:
        self.rounds = rounds
        # Fast math has another exp() and another division, which can change the last bit.
        self.library = build("passes", [f"-DGROUPS={groups}"], fast_math=False)

    def stream(self) -> int | None:
        return torch.cuda.current_stream().cuda_stream

    def rotate_and_store(
        self,
        qk: Tensor,
        v: Tensor,
        cos: Tensor,
        sin: Tensor,
        slots: Tensor,
        keys: Tensor,
        values: Tensor,
    ) -> Tensor:
        tokens, heads, dim = qk.shape
        kv_heads = v.shape[1]
        q = torch.empty((tokens, heads - kv_heads, dim), dtype=qk.dtype, device=qk.device)
        for tensor in (qk, v, cos, sin, keys, values):
            if tensor.dtype != torch.float16:
                raise TypeError(f"needs float16, got {tensor.dtype}")
        for tensor in (qk, v):  # their rows may lie apart, but each has to be in one piece
            if tensor.stride()[1:] != (dim, 1):
                raise ValueError("the heads of a token have to follow each other")
        if slots.dtype != torch.int64:
            raise TypeError(f"needs int64 for the slots, got {slots.dtype}")
        pointers = [pointer(t) for t in (qk, v, cos, sin, slots, q, keys, values)]
        sizes = (tokens, heads - kv_heads, kv_heads, dim, qk.stride(0), v.stride(0))
        self.launch("launch_rotate_and_store", pointers, sizes)
        return q

    def gated(self, both: Tensor) -> Tensor:
        if both.dtype != torch.float16:
            raise TypeError(f"needs float16, got {both.dtype}")
        tokens, width = both.shape[0], both.shape[1] // 2
        out = torch.empty((tokens, width), dtype=both.dtype, device=both.device)
        pointers = [pointer(t) for t in (both.contiguous(), out)]
        self.launch("launch_gated", pointers, (tokens, width, self.rounds))
        return out

    def launch(self, name: str, pointers: list[ctypes.c_void_p], sizes: tuple[int, ...]) -> None:
        stream = ctypes.c_void_p(self.stream())
        error = getattr(self.library, name)(*pointers, *map(ctypes.c_int, sizes), stream)
        if error:
            raise RuntimeError(f"{name} failed, CUDA error {error}")


def fits(config: ModelConfig, dtype: torch.dtype) -> bool:
    """The kernels load 8 numbers at once, so rows and half rows have to be made of such groups."""
    aligned = config.head_dim % 16 == 0 and config.intermediate_size % 8 == 0
    return aligned and dtype == torch.float16


def best_passes(config: ModelConfig, device: torch.device, dtype: torch.dtype) -> Passes:
    if device.type == "cuda" and shutil.which("nvcc") and fits(config, dtype):
        return Fused()
    return Separate()
