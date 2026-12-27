"""Weights of 4 bits, for GPUs that wait for memory.

With few requests, a decode step spends most of its time reading the weights once. Here every group
of 32 weights in a row of a matrix becomes 32 numbers from 0 to 15, with a scale and an offset in
float16. That is 5 bits per weight instead of 16.

    weight = offset + scale * number

The kernels multiply without writing the original weights anywhere. For a long part of a prompt it
is faster to restore a matrix and use the ordinary product, because hundreds of tokens share it.
"""

from __future__ import annotations

import ctypes
import shutil
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor

from .nvcc import build, pointer

HERE = Path(__file__).parent
GROUP = 32
PER_WORD = 8


@dataclass(frozen=True, eq=False)
class FourBit:
    """A matrix [rows, columns]. Number c of a row is in bits 4(c % 8) to 4(c % 8) + 3 of its word
    c // 8."""

    words: Tensor  # [rows, columns / 8], int32
    lines: Tensor  # [rows, columns / 32, 2], float16: the offset and the scale of each group

    @property
    def shape(self) -> tuple[int, int]:
        return self.words.shape[0], self.words.shape[1] * PER_WORD

    @property
    def device(self) -> torch.device:
        return self.words.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lines.dtype

    @property
    def bytes(self) -> int:
        return self.words.nbytes + self.lines.nbytes

    def to(self, device: str | torch.device) -> FourBit:
        return FourBit(self.words.to(device), self.lines.to(device))

    def __len__(self) -> int:
        return len(self.words)

    def split(self, sizes: list[int]) -> list[FourBit]:
        parts = zip(self.words.split(sizes), self.lines.split(sizes), strict=True)
        return [FourBit(*part) for part in parts]

    @staticmethod
    def cat(parts: list[FourBit]) -> FourBit:
        return FourBit(torch.cat([p.words for p in parts]), torch.cat([p.lines for p in parts]))

    def __getitem__(self, rows: Tensor) -> Tensor:
        """Some rows as they were, for looking up embeddings."""
        return restore(FourBit(self.words[rows], self.lines[rows]))


def quantize(weight: Tensor, rounds: int = 4) -> FourBit:
    """Round to the nearest. A few thousand rows at a time, as the steps in between need memory."""
    if weight.shape[1] % GROUP:
        raise ValueError(f"4-bit weights need rows of a multiple of {GROUP}, not {weight.shape[1]}")
    parts = []
    for rows in weight.split(4096):
        w = rows.view(len(rows), -1, GROUP).float()
        scale, offset = fit(w, rounds)
        parts.append(pack(nearest(w, scale, offset).flatten(1), scale, offset))
    return FourBit.cat(parts)


def fit(w: Tensor, rounds: int = 4, importance: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """A scale and an offset for each group [..., GROUP], with as much precision as is stored.

    The numbers follow from scale and offset by rounding, and the best scale and offset for given
    numbers from least squares. Taking turns, the error can only fall. `importance` [GROUP] says how
    much a squared error counts in each column.
    """
    share = torch.ones(GROUP, device=w.device) if importance is None else importance
    share = share / share.sum()
    offset, highest = w.aminmax(dim=-1)
    scale = ((highest - offset) / 15).clamp(min=1e-7)
    mean = (w * share).sum(-1)
    for _ in range(rounds):
        numbers = nearest(w, scale, offset)
        center = (numbers * share).sum(-1)
        away = numbers - center[..., None]
        spread = (away.square() * share).sum(-1)
        scale = (away * (w - mean[..., None]) * share).sum(-1) / spread.clamp(min=1e-4)
        offset = mean - scale * center
    return scale.half(), offset.half()


def nearest(w: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    scale = scale[..., None].float().clamp(min=1e-7)
    return ((w - offset[..., None].float()) / scale).round_().clamp_(0, 15)


def pack(numbers: Tensor, scale: Tensor, offset: Tensor) -> FourBit:
    numbers = numbers.to(torch.int32).view(len(numbers), -1, PER_WORD)
    words = numbers[..., 0].clone()
    for i in range(1, PER_WORD):
        words |= numbers[..., i] << (4 * i)
    return FourBit(words, torch.stack((offset, scale), dim=-1))


def restore(weight: FourBit) -> Tensor:
    """The matrix in float16, as near as 4 bits get."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=weight.device)
    numbers = (weight.words[..., None] >> shifts) & 15
    offset, scale = weight.lines[..., None, 0], weight.lines[..., None, 1]
    groups = numbers.view(*weight.lines.shape[:-1], GROUP).to(weight.dtype)
    return torch.addcmul(offset, scale, groups).flatten(-2)


class Product(Protocol):
    """x [tokens, columns] times the transposed matrix, so [tokens, rows]."""

    def __call__(self, x: Tensor, weight: FourBit) -> Tensor: ...


def portable(x: Tensor, weight: FourBit) -> Tensor:
    return F.linear(x, restore(weight).to(x.dtype))


def best_product(device: torch.device) -> Product:
    if device.type == "mps":
        return MetalProduct()
    if device.type == "cuda" and shutil.which("nvcc"):
        return CudaProduct()
    return portable


class TiledProduct:
    """Up to `few` tokens are multiplied with the 4-bit numbers, and more with a restored matrix.

    Tokens that are multiplied together share what is read. `tiles` has the numbers of tokens for
    which there is a kernel, largest first.
    """

    few: int
    tiles: tuple[int, ...]

    def __call__(self, x: Tensor, weight: FourBit) -> Tensor:
        if x.shape[0] > self.few:
            return F.linear(x, self.restore(weight))
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        x, begin = x.contiguous(), 0
        for tokens in self.tiles:
            if tiles := (len(x) - begin) // tokens:
                end = begin + tiles * tokens
                self.launch(tokens, tiles, x[begin:end], weight, out[begin:end])
                begin = end
        return out

    def launch(self, tokens: int, tiles: int, x: Tensor, weight: FourBit, out: Tensor) -> None:
        raise NotImplementedError

    def restore(self, weight: FourBit) -> Tensor:
        raise NotImplementedError


class MetalProduct(TiledProduct):
    tiles = (4, 2, 1)  # eight would not fit into the registers

    def __init__(self, few: int = 12) -> None:
        source = Template((HERE / "quantized.metal").read_text())
        self.few = few
        self.kernels = {
            n: torch.mps.compile_shader(source.substitute(TOKENS=n)) for n in self.tiles
        }

    def launch(self, tokens: int, tiles: int, x: Tensor, weight: FourBit, out: Tensor) -> None:
        rows, columns = weight.shape
        self.kernels[tokens].four_bit_product(
            weight.words,
            weight.lines,
            x,
            out,
            columns,
            rows,
            threads=(-(-rows // 8) * 64, tiles),
            group_size=(64, 1),
        )

    def restore(self, weight: FourBit) -> Tensor:
        out = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
        self.kernels[1].restore(weight.words, weight.lines, out, threads=weight.words.numel())
        return out


class CudaProduct(TiledProduct):
    tiles = (8, 4, 2, 1)

    def __init__(self, few: int = 16, groups: int = 4, rows: int = 4) -> None:
        self.few = few
        self.library = build("quantized", [f"-DGROUPS={groups}", f"-DROWS={rows}"])

    def stream(self) -> int | None:
        return torch.cuda.current_stream().cuda_stream

    def launch(self, tokens: int, tiles: int, x: Tensor, weight: FourBit, out: Tensor) -> None:
        for name, tensor in (("x", x), ("the offsets and scales", weight.lines)):
            if tensor.dtype != torch.float16:
                raise TypeError(f"{name} must be float16, got {tensor.dtype}")
        rows, columns = weight.shape
        pointers = [pointer(t) for t in (weight.words, weight.lines, x, out)]
        sizes = [ctypes.c_int(n) for n in (columns, rows, tiles, tokens)]
        check(self.library.launch_product(*pointers, *sizes, ctypes.c_void_p(self.stream())))

    def restore(self, weight: FourBit) -> Tensor:
        out = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
        pointers = [pointer(t) for t in (weight.words, weight.lines, out)]
        count = ctypes.c_int(weight.words.numel())
        check(self.library.launch_restore(*pointers, count, ctypes.c_void_p(self.stream())))
        return out


def check(error: int) -> None:
    if error:
        raise RuntimeError(f"a kernel for 4-bit weights failed to launch, CUDA error {error}")
