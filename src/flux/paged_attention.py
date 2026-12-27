"""Attention for the decode batch: one new token per request over a scattered history.

Every implementation takes the same arguments and returns the same result:

    q        [requests, kv_heads, queries_per_kv_head, head_dim]
    keys     [slots, kv_heads, head_dim], the whole pool, and `values` alike
    blocks   [requests, table_width], int32, short tables padded with block 0
    lengths  [requests], int32, tokens of history including the new one
"""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path
from string import Template
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .nvcc import build, pointer

HERE = Path(__file__).parent


class DecodeAttention(Protocol):
    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, lengths: Tensor
    ) -> Tensor: ...


def gather(pool: Tensor, blocks: Tensor, block_size: int) -> Tensor:
    """Copy blocks into a contiguous [..., kv_heads, context, head_dim] tensor."""
    paged = pool.view(-1, block_size, *pool.shape[1:])
    return paged[blocks].flatten(-4, -3).transpose(-3, -2)


class GatherAttention:
    """The portable version, and the reference the kernels are tested against.

    It touches the history three times: the copy reads and writes it, then attention reads the
    copy. Every request is also padded to the longest history in the batch.
    """

    def __init__(self, block_size: int) -> None:
        self.block_size = block_size

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, lengths: Tensor
    ) -> Tensor:
        positions = torch.arange(blocks.shape[1] * self.block_size, device=q.device)
        return F.scaled_dot_product_attention(
            q,
            gather(keys, blocks, self.block_size),
            gather(values, blocks, self.block_size),
            attn_mask=(positions < lengths[:, None])[:, None, None],
        )


GROUPS = 4
"""Threads per (request, KV head), in units of 32. More helps one long history and hurts many
short ones. On an M1, 4 was best or close to it everywhere from 1 to 64 requests."""

CUDA_GROUPS, CUDA_AHEAD, CUDA_TARGET_BLOCKS = 8, 8, 640
"""The best of 30 settings on a T4 (`bench/tune_cuda.py`). `ahead` is how many loads each warp
starts before it waits for the first. The last one is explained in `CudaAttention`."""


def kernel_defines(config: ModelConfig, block_size: int, groups: int = GROUPS) -> list[str]:
    if config.head_dim % 32:
        raise ValueError("the kernels need head_dim to be a multiple of 32")
    return [
        f"-DQUERIES={config.queries_per_kv_head}",
        f"-DDIM={config.head_dim}",
        f"-DBLOCK={block_size}",
        f"-DGROUPS={groups}",
    ]


def cuda_defines(
    config: ModelConfig, block_size: int, groups: int = CUDA_GROUPS, ahead: int = CUDA_AHEAD
) -> list[str]:
    return [*kernel_defines(config, block_size, groups), f"-DAHEAD={ahead}"]


class MetalAttention:
    """Reads each request's own history once, in place, on Apple GPUs."""

    def __init__(self, config: ModelConfig, block_size: int) -> None:
        values = dict(d.removeprefix("-D").split("=") for d in kernel_defines(config, block_size))
        source = Template((HERE / "paged_attention.metal").read_text()).substitute(values)
        self.kernel = torch.mps.compile_shader(source).paged_decode

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, lengths: Tensor
    ) -> Tensor:
        out = torch.empty_like(q)
        threads = GROUPS * 32
        self.kernel(
            q.contiguous(),
            keys,
            values,
            blocks,
            lengths,
            out,
            blocks.shape[1],
            keys.shape[1],
            threads=q.shape[0] * q.shape[1] * threads,
            group_size=threads,
        )
        return out


class CudaAttention:
    """The same kernel for NVIDIA GPUs, compiled with nvcc the first time it is needed.

    With few requests, one thread block per KV head would leave most of the GPU idle. Long
    histories are therefore split until there are about `target_blocks` blocks of work.
    """

    def __init__(
        self,
        config: ModelConfig,
        block_size: int,
        groups: int = CUDA_GROUPS,
        ahead: int = CUDA_AHEAD,
        target_blocks: int = CUDA_TARGET_BLOCKS,
        always: int | None = None,
    ) -> None:
        """`always` splits every history into so many parts, however many requests there are. The
        parts are added up in the same order then, and the result has the same bits."""
        self.target_blocks, self.always = target_blocks, always
        self.split_tokens = groups * 32  # one chunk per warp, the least worth its own block
        self.block_size = block_size
        defines = cuda_defines(config, block_size, groups, ahead)
        self.library = build("paged_attention", defines)

    def splits(self, requests: int, kv_heads: int, longest: int) -> int:
        if self.always:
            return self.always
        wanted = self.target_blocks // (requests * kv_heads)
        return max(1, min(wanted, longest // self.split_tokens))

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, lengths: Tensor
    ) -> Tensor:
        splits = self.splits(q.shape[0], q.shape[1], blocks.shape[1] * self.block_size)
        stream = torch.cuda.current_stream().cuda_stream
        return self.call(self.library, q, keys, values, blocks, lengths, splits, stream)

    @staticmethod
    def call(
        library: ctypes.CDLL,
        q: Tensor,
        keys: Tensor,
        values: Tensor,
        blocks: Tensor,
        lengths: Tensor,
        splits: int,
        stream: int | None,
    ) -> Tensor:
        for name, tensor in (("q", q), ("keys", keys), ("values", values)):
            if tensor.dtype != torch.float16:
                raise TypeError(f"{name} must be float16, got {tensor.dtype}")
        requests, kv_heads = q.shape[:2]
        q, out = q.contiguous(), torch.empty_like(q, memory_format=torch.contiguous_format)
        size = requests * kv_heads * splits * library.partial_bytes() if splits > 1 else 0
        partials = torch.empty(size, dtype=torch.uint8, device=q.device)
        tensors = (q, keys, values, blocks, lengths, out, partials)
        pointers = [pointer(t) for t in tensors]
        sizes = [ctypes.c_int(n) for n in (requests, blocks.shape[1], kv_heads, splits)]
        error = library.paged_decode(*pointers, *sizes, ctypes.c_void_p(stream))
        if error:
            raise RuntimeError(f"paged_decode failed to launch, CUDA error {error}")
        return out


class OneByOne:
    """Another attention, but for each request on its own, so that no other can change its bits."""

    def __init__(self, attention: DecodeAttention, block_size: int) -> None:
        self.attention, self.block_size = attention, block_size

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, lengths: Tensor
    ) -> Tensor:
        rows = []
        for i, length in enumerate(lengths.tolist()):
            own = blocks[i : i + 1, : -(-length // self.block_size)]
            rows.append(self.attention(q[i : i + 1], keys, values, own, lengths[i : i + 1]))
        return torch.cat(rows)


def best_attention(
    config: ModelConfig,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
    invariant: bool = False,
) -> DecodeAttention:
    """The kernel for this device if there is one, otherwise the portable version. An `invariant`
    one gives a request the same bits in any batch, as the Metal kernel always does."""
    if dtype == torch.float16 and config.head_dim % 32 == 0:
        if device.type == "mps":
            return MetalAttention(config, block_size)
        if device.type == "cuda" and shutil.which("nvcc"):
            return CudaAttention(config, block_size, always=8 if invariant else None)
    portable = GatherAttention(block_size)
    return OneByOne(portable, block_size) if invariant else portable
