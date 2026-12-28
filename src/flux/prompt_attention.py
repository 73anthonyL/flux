"""Attention for a part of a prompt: many tokens in a row that look back at the same history.

Every implementation takes the same arguments and returns the same result:

    q       [tokens, kv_heads, queries_per_kv_head, head_dim]
    keys    [slots, kv_heads, head_dim], the whole pool, and `values` alike
    blocks  [blocks], int32, the history up to the last token
    start   the position of the first token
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
from .paged_attention import gather


class PromptAttention(Protocol):
    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, start: int, block_size: int
    ) -> Tensor: ...


def causal_mask(start: int, tokens: int, context: int, like: Tensor) -> Tensor:
    """[tokens, context], added to the scores: -inf where a token would see a later one."""
    seen = torch.arange(context, device=like.device)
    later = seen > torch.arange(start, start + tokens, device=like.device)[:, None]
    mask = torch.zeros(later.shape, dtype=like.dtype, device=like.device)
    return mask.masked_fill_(later, float("-inf"))


class CopyingAttention:
    """The portable version: copies the blocks into one piece for PyTorch's attention."""

    def __init__(self) -> None:
        self._latest: tuple[tuple, Tensor] | None = None

    def mask(self, start: int, tokens: int, context: int, like: Tensor) -> Tensor:
        """All layers of a step need the same one, so the latest is kept."""
        wanted = (start, tokens, context, like.dtype, like.device)
        if self._latest is None or self._latest[0] != wanted:
            self._latest = wanted, causal_mask(start, tokens, context, like)
        return self._latest[1]

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, start: int, block_size: int
    ) -> Tensor:
        tokens, _, sharing, _ = q.shape
        k, v = (gather(pool, blocks, block_size) for pool in (keys, values))
        mask = self.mask(start, tokens, k.shape[-2], q)
        if tokens % 32 == 1:
            # The kernel of PyTorch 2.11 for NVIDIA GPUs works on 32 queries at a time. One that is
            # alone in the last 32 gets the mask of the first and sees almost nothing.
            q, mask = (torch.cat((x, x[-1:])) for x in (q, mask))
        # The KV heads are a batch here, so that one mask serves all heads.
        y = F.scaled_dot_product_attention(
            q.permute(1, 2, 0, 3),
            k[:, None].expand(-1, sharing, -1, -1),
            v[:, None].expand(-1, sharing, -1, -1),
            attn_mask=mask,
        )
        return y[:, :, :tokens].permute(2, 0, 1, 3)


CUDA_ROWS, CUDA_TILE, CUDA_PREFETCH = 16, 32, True
CUDA_WARPS = (8, 4, 2)
CUDA_TARGET_BLOCKS = 80
"""A T4 has 40 processors, and each can hold several blocks of this kernel at once."""


def cuda_defines(
    head_dim: int, rows: int = CUDA_ROWS, tile: int = CUDA_TILE, prefetch: bool = CUDA_PREFETCH
) -> list[str]:
    return [f"-DDIM={head_dim}", f"-DROWS={rows}", f"-DTILE={tile}", f"-DPREFETCH={int(prefetch)}"]


class TensorCoreAttention:
    """Reads the history in place and multiplies on the tensor cores, see prompt_attention.cu."""

    def __init__(
        self,
        config: ModelConfig,
        rows: int = CUDA_ROWS,
        tile: int = CUDA_TILE,
        prefetch: bool = CUDA_PREFETCH,
        target_blocks: int = CUDA_TARGET_BLOCKS,
    ) -> None:
        self.dim, self.rows, self.target_blocks = config.head_dim, rows, target_blocks
        defines = cuda_defines(config.head_dim, rows, tile, prefetch)
        self.library = build("prompt_attention", defines)

    def stream(self) -> int | None:
        return torch.cuda.current_stream().cuda_stream

    def warps(self, tokens: int, kv_heads: int, sharing: int) -> int:
        """How many share a copy of the history. More of them copy less, but make fewer blocks."""
        every = -(-tokens // self.rows) * sharing * kv_heads
        enough = (n for n in CUDA_WARPS if every >= n * self.target_blocks)
        return next(enough, CUDA_WARPS[-1])

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, blocks: Tensor, start: int, block_size: int
    ) -> Tensor:
        tokens, kv_heads, sharing, dim = q.shape
        for tensor in (q, keys, values):
            if tensor.dtype != torch.float16:
                raise TypeError(f"needs float16, got {tensor.dtype}")
        if blocks.dtype != torch.int32:
            raise TypeError(f"needs int32 for the blocks, got {blocks.dtype}")
        if dim != self.dim or len(blocks) * block_size < start + tokens:
            raise ValueError("the heads or the history have another size")
        q, out = q.contiguous(), torch.empty_like(q, memory_format=torch.contiguous_format)
        pointers = [pointer(t) for t in (q, keys, values, blocks, out)]
        warps = self.warps(tokens, kv_heads, sharing)
        sizes = map(ctypes.c_int, (start, tokens, kv_heads, sharing, block_size, warps))
        error = self.library.launch_attend(*pointers, *sizes, ctypes.c_void_p(self.stream()))
        if error:
            raise RuntimeError(f"launch_attend failed, CUDA error {error}")
        return out


def best_prompt_attention(
    config: ModelConfig, device: torch.device, dtype: torch.dtype
) -> PromptAttention:
    if (
        device.type == "cuda"
        and dtype == torch.float16
        and config.head_dim % 8 == 0
        and shutil.which("nvcc")
        and torch.cuda.get_device_capability() >= (7, 5)  # older ones lack the instruction
    ):
        return TensorCoreAttention(config)
    return CopyingAttention()
