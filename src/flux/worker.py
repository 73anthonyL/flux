"""The part of a step that runs on a GPU: from a list of numbers to the logits."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain, islice

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .adapters import Bank
from .invariant import Invariant
from .model import Batch, DecodeGroup, KVPool, Model, PromptChunk
from .paged_attention import DecodeAttention, best_attention

Copies = dict[int, int]
NOTHING: Copies = {}


@dataclass(frozen=True)
class Layout:
    """All that a GPU needs to know about a step. Every GPU of a split model gets the same one."""

    tokens: list[int]  # decodes and their guesses first, then the chunks
    positions: list[int]
    slots: list[int]  # where each token's KV entry goes: block * block_size + offset
    sample: list[int]  # which tokens need logits
    pending: list[int]  # which tokens the step before this one is still computing
    source: list[int]  # and in which row of its results they will be
    tables: list[int]  # the blocks of each decode's history, padded to equal width with block 0
    lengths: list[int]  # the history of each decode, in tokens
    chunks: list[tuple[int, int, list[int]]]  # first position, last position + 1, blocks
    saves: Copies  # to main memory, slot -> block
    loads: Copies  # and from there, block -> slot
    adapters: list[int]  # each token's slot in the bank of adapters or -1, empty if nobody has one


def upload(values: list, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Copy to the device. An ordinary copy to an NVIDIA GPU first waits for all earlier work, which
    would undo overlapping. One from pinned memory takes its place in the queue instead."""
    if device.type == "cuda":
        return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)
    return torch.tensor(values, dtype=dtype, device=device)


AT_ONCE = 64
"""Blocks to copy together, 29 MB for Qwen2.5-1.5B."""


def batched(items: Iterable, size: int) -> Iterator[list]:
    items = iter(items)
    while part := list(islice(items, size)):
        yield part


class Slots:
    """KV entries in main memory, one row per slot. `MainMemory` knows what is in them.

    On an NVIDIA GPU the copies run on its stream, after the last step and before the next one, so
    nothing here waits for them.
    """

    def __init__(self, pool: KVPool, num_slots: int) -> None:
        self.pool = pool
        self.on_nvidia = pool.all.device.type == "cuda"
        tensors, _, heads, width = pool.all.shape
        self.data = torch.empty(
            (num_slots, tensors, pool.block_size, heads, width),
            dtype=pool.all.dtype,
            pin_memory=self.on_nvidia,
        )

    def _rows(self, blocks: list[int]) -> torch.Tensor:
        size, device = self.pool.block_size, self.pool.all.device
        first = torch.tensor(blocks, device=device) * size
        return (first[:, None] + torch.arange(size, device=device)).flatten()

    def copy(self, saves: dict[int, int], loads: dict[int, int]) -> None:
        """All saves, then all loads. In pieces, since each takes its size in free GPU memory."""
        for part in batched(saves.items(), AT_ONCE):
            self._copy(dict(part), {})
        for part in batched(loads.items(), AT_ONCE):
            self._copy({}, dict(part))

    def _copy(self, saves: dict[int, int], loads: dict[int, int]) -> None:
        whole = self.pool.all
        tensors, _, heads, width = whole.shape
        if saves:
            rows = whole.index_select(1, self._rows(list(saves.values())))
            rows = rows.view(tensors, len(saves), -1, heads, width).transpose(0, 1).contiguous()
            for slot, row in zip(saves, rows, strict=True):
                self.data[slot].copy_(row, non_blocking=self.on_nvidia)
        if loads:
            shape = (len(loads), *self.data.shape[1:])
            rows = torch.empty(shape, dtype=whole.dtype, device=whole.device)
            for slot, row in zip(loads.values(), rows, strict=True):
                row.copy_(self.data[slot], non_blocking=self.on_nvidia)
            whole.index_copy_(1, self._rows(list(loads)), rows.transpose(0, 1).flatten(1, 2))


class Worker:
    """One GPU with its share of the model and of the KV entries."""

    def __init__(
        self,
        model: Model,
        num_blocks: int,
        block_size: int,
        num_slots: int = 0,
        decode_attention: DecodeAttention | None = None,
        bank: Bank | None = None,
    ) -> None:
        self.model = model
        self.bank = bank
        self.block_size = block_size
        self.invariant = isinstance(model.product, Invariant)
        self.decode_attention = decode_attention or best_attention(
            model.config, block_size, model.device, model.dtype, self.invariant
        )
        self.pool = KVPool(model.config, num_blocks, block_size, model.dtype, model.device)
        self.slots = Slots(self.pool, num_slots) if num_slots else None

    def copy(self, saves: Copies, loads: Copies) -> None:
        if self.slots is not None:
            self.slots.copy(saves, loads)

    def run(self, layout: Layout, chosen: torch.Tensor | None = None) -> torch.Tensor | None:
        """`chosen` are the tokens of the step before, which only the first GPU has."""
        return self.model.forward(self.batch(layout, chosen), self.pool, self.decode_attention)

    def batch(self, layout: Layout, chosen: torch.Tensor | None = None) -> Batch:
        size, device = self.block_size, self.model.device
        # A transfer to the GPU costs about the same whatever its size, so make only one.
        lists = [layout.tokens, layout.positions, layout.slots, layout.sample, layout.pending]
        lists += [layout.source, layout.tables, layout.lengths, layout.adapters]
        lists += [blocks for _, _, blocks in layout.chunks]
        packed = upload([*chain(*lists)], torch.int32, device).split([len(x) for x in lists])
        tokens, positions, slots, sample, pending, source, tables, lengths = packed[:8]
        adapters, *chunk_blocks = packed[8:]
        if len(pending):
            if self.model.rank == 0:
                tokens[pending] = chosen[source]
            if self.model.config.gpus > 1:
                dist.broadcast(tokens, 0)

        num_decodes = len(layout.lengths)
        if self.invariant:
            # Tokens of a prompt become rows like decodes, because PyTorch's attention rounds
            # differently for every size of a chunk.
            histories = [tables.view(num_decodes, -1)] if num_decodes else []
            for (first, last, _), table in zip(layout.chunks, chunk_blocks, strict=True):
                histories.append(table.expand(last - first, -1))
                lengths = torch.cat((lengths, torch.arange(first, last, device=device) + 1))
            width = max(table.shape[1] for table in histories)
            tables = torch.cat([F.pad(t, (0, width - t.shape[1])) for t in histories])
            group = DecodeGroup(tables, lengths.int())
            return Batch(tokens, positions, slots.long(), sample, len(tokens), group, [])
        in_use = None
        if layout.adapters:
            in_use = self.bank.in_use(adapters, max(layout.adapters) + 1)
        prompt_chunks, begin = [], num_decodes
        for (first, last, _), table in zip(layout.chunks, chunk_blocks, strict=True):
            context = torch.arange(len(table) * size, device=device)
            later = context > torch.arange(first, last, device=device)[:, None]
            mask = torch.zeros(later.shape, dtype=self.model.dtype, device=device)
            prompt_chunks.append(
                PromptChunk(
                    begin=begin,
                    end=begin + last - first,
                    blocks=table,
                    mask=mask.masked_fill_(later, float("-inf")),
                )
            )
            begin += last - first
        return Batch(
            tokens=tokens,
            positions=positions,
            slots=slots.long(),
            sample=sample,
            num_decodes=num_decodes,
            decodes=DecodeGroup(tables.view(num_decodes, -1), lengths) if num_decodes else None,
            chunks=prompt_chunks,
            adapters=in_use,
        )
