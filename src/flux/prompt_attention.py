"""Attention for parts of prompts: many tokens in a row that look back at the same history.

Every implementation takes the same arguments and returns the same result:

    q       [tokens, kv_heads, queries_per_kv_head, head_dim], for the tokens of all chunks in order
    keys    [slots, kv_heads, head_dim], the whole pool, and `values` alike
"""

from __future__ import annotations

import ctypes
import shutil
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .nvcc import build, pointer
from .paged_attention import gather


@dataclass(frozen=True)
class PromptChunk:
    """Several consecutive tokens of one request."""

    begin: int  # position of its tokens in the packed batch
    end: int
    blocks: Tensor  # [blocks], int32, its history up to its last token
    start: int  # position of its first token in the prompt


class PromptAttention(Protocol):
    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, chunks: list[PromptChunk], block_size: int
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
        self._chunks: list[PromptChunk] | None = None
        self._masks: list[Tensor] = []

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, chunks: list[PromptChunk], block_size: int
    ) -> Tensor:
        if self._chunks is not chunks:  # all layers of a step need the same masks
            sizes = [(c.start, c.end - c.begin, len(c.blocks) * block_size) for c in chunks]
            self._chunks, self._masks = chunks, [causal_mask(*size, like=q) for size in sizes]
        out = []
        for chunk, mask in zip(chunks, self._masks, strict=True):
            rows = slice(chunk.begin - chunks[0].begin, chunk.end - chunks[0].begin)
            k, v = (gather(pool, chunk.blocks, block_size) for pool in (keys, values))
            out.append(self.attend(q[rows], k, v, mask))
        return torch.cat(out) if len(out) > 1 else out[0]

    def attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        tokens, _, sharing, _ = q.shape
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


# Queries of a warp and warps that share a copy of the history, and the microseconds that such a
# block needs for 32 tokens of the history on a T4 when few blocks run.
CUDA_SHAPES = {(32, 8): 5.7, (16, 8): 3.2, (16, 4): 2.2}
CUDA_AT_ONCE = 20
"""So many blocks run without slowing each other down, judged by results/t4_run11/joined.json. With
these numbers the choice cost 0.6% on average there, and 0.3% in two runs that did not judge it."""
MOST_CHUNKS = 64  # in one launch


class CudaChunk(ctypes.Structure):
    _fields_ = [
        ("table", ctypes.c_void_p),
        *((name, ctypes.c_int) for name in ("row", "tokens", "start", "first_block")),
    ]


class TensorCoreAttention:
    """Reads the history in place and multiplies on the tensor cores, see prompt_attention.cu."""

    def __init__(self, config: ModelConfig) -> None:
        self.dim = config.head_dim
        self.library = build("prompt_attention", [f"-DDIM={config.head_dim}"])
        self._chunks: list[PromptChunk] | None = None
        self._launches: list[tuple] = []

    def stream(self) -> int | None:
        return torch.cuda.current_stream().cuda_stream

    def shape(self, sizes: list[tuple[int, int]], kv_heads: int, sharing: int) -> tuple[int, int]:
        """The fastest for chunks of (tokens, tokens before them).

        Queries that share a copy of the history save work, but make fewer blocks, and one block has
        to read the whole history. So a launch takes as long as its longest block, or as all of them
        on the processors that there are.
        """

        def estimate(shape: tuple[int, int]) -> float:
            rows, warps = shape
            longest = total = 0.0
            for tokens, before in sizes:
                blocks = -(-(-(-tokens // rows) * sharing) // warps) * kv_heads
                longest = max(longest, before + tokens)
                total += blocks * (before + tokens / 2)  # the first tokens do not see the last
            return max(longest, total / CUDA_AT_ONCE) * CUDA_SHAPES[shape]

        return min(CUDA_SHAPES, key=estimate)

    def launches(
        self, chunks: list[PromptChunk], block_size: int, kv_heads: int, sharing: int
    ) -> list[tuple]:
        """What the C function needs to know about the chunks: the same for all layers of a step."""
        for c in chunks:
            if c.blocks.dtype != torch.int32:
                raise TypeError(f"needs int32 for the blocks, got {c.blocks.dtype}")
            if len(c.blocks) * block_size < c.start + c.end - c.begin:
                raise ValueError("the history has more tokens than its blocks")
        launches = []
        for i in range(0, len(chunks), MOST_CHUNKS):
            some = chunks[i : i + MOST_CHUNKS]
            sizes = [(c.end - c.begin, c.start) for c in some]
            rows, warps = self.shape(sizes, kv_heads, sharing)
            first = chunks[0].begin
            each = [
                CudaChunk(c.blocks.data_ptr(), c.begin - first, c.end - c.begin, c.start, 0)
                for c in some
            ]
            sizes = (len(some), kv_heads, sharing, block_size, rows, warps)
            launches.append(((CudaChunk * len(some))(*each), *map(ctypes.c_int, sizes)))
        return launches

    def __call__(
        self, q: Tensor, keys: Tensor, values: Tensor, chunks: list[PromptChunk], block_size: int
    ) -> Tensor:
        for tensor in (q, keys, values):
            if tensor.dtype != torch.float16:
                raise TypeError(f"needs float16, got {tensor.dtype}")
        if q.shape[-1] != self.dim or len(q) != chunks[-1].end - chunks[0].begin:
            raise ValueError("the queries have another size")
        if self._chunks is not chunks:
            _, kv_heads, sharing, _ = q.shape
            self._chunks = chunks
            self._launches = self.launches(chunks, block_size, kv_heads, sharing)
        q, out = q.contiguous(), torch.empty_like(q, memory_format=torch.contiguous_format)
        pointers = [pointer(t) for t in (q, keys, values, out)]
        for launch in self._launches:
            error = self.library.launch_attend(*pointers, *launch, ctypes.c_void_p(self.stream()))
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
