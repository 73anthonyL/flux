"""Runs a planned step, either on a real model or on a simulated clock."""

from __future__ import annotations

import random
import time
from itertools import chain
from typing import Protocol

import torch

from .config import ModelConfig
from .cost_model import CostModel, StepShape
from .kv_cache import KVCache
from .model import Batch, DecodeGroup, KVPool, PromptChunk, Qwen2
from .paged_attention import DecodeAttention, best_attention
from .scheduler import Chunk, Request


def split(plan: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    return [c for c in plan if c.count == 1], [c for c in plan if c.count > 1]


def step_shape(plan: list[Chunk], block_size: int) -> StepShape:
    def padded(tokens: int) -> int:
        return -(-tokens // block_size) * block_size

    singles, chunks = split(plan)
    return StepShape(
        decodes=len(singles),
        decode_context=max((padded(c.end) for c in singles), default=0),
        decode_entries=sum(c.end for c in singles),
        chunks=tuple((c.count, padded(c.end)) for c in chunks),
        samples=sum(c.samples for c in plan),
    )


class Executor(Protocol):
    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, int]:
        """Run the step and return one new token for each request that produced one."""
        ...

    def now(self) -> float: ...

    def wait_until(self, when: float) -> None: ...


class SimExecutor:
    """Advances a virtual clock by the predicted step time. Token values are meaningless."""

    def __init__(self, cost: CostModel) -> None:
        self.cost = cost
        self.clock = 0.0

    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, int]:
        self.clock += self.cost.step_time(step_shape(plan, cache.block_size))
        # A distinct token per position keeps outputs from matching each other in the cache.
        return {c.request.id: -(c.request.id * 1_000_003 + c.end) - 1 for c in plan if c.samples}

    def now(self) -> float:
        return self.clock

    def wait_until(self, when: float) -> None:
        self.clock = max(self.clock, when)


def choose(logits: torch.Tensor, requests: list[Request]) -> torch.Tensor:
    """The next token of each request, one row of logits each.

    Temperature 0 takes the likeliest token. Otherwise the token is drawn from the smallest set
    of likeliest tokens whose probability reaches top_p. The random number depends only on the
    request's seed and the position, so neither batching nor preemption changes an output.
    """
    greedy = logits.argmax(-1)
    if not any(r.temperature for r in requests):
        return greedy

    def column(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=logits.device)[:, None]

    temperature = column([r.temperature for r in requests])
    scaled = logits.float() / torch.where(temperature > 0, temperature, 1.0)
    p, tokens = scaled.softmax(-1).sort(-1, descending=True)
    before = p.cumsum(-1) - p  # probability of everything likelier
    kept = p * (before < column([r.top_p for r in requests]))
    draws = column([random.Random(f"{r.seed}:{len(r.tokens)}").random() for r in requests])
    reached = kept.cumsum(-1) > draws * kept.sum(-1, keepdim=True)
    drawn = tokens.gather(-1, reached.int().argmax(-1, keepdim=True))
    return torch.where(temperature > 0, drawn, greedy[:, None])[:, 0]


class TorchExecutor:
    def __init__(
        self,
        model: Qwen2,
        num_blocks: int,
        block_size: int,
        decode_attention: DecodeAttention | None = None,
    ) -> None:
        self.model = model
        self.decode_attention = decode_attention or best_attention(
            model.config, block_size, model.device, model.dtype
        )
        self.pool = KVPool(model.config, num_blocks, block_size, model.dtype, model.device)
        self.block_size = block_size
        self.restart_clock()

    @staticmethod
    def blocks_that_fit(config: ModelConfig, block_size: int, bytes_: int, dtype_bytes: int) -> int:
        return bytes_ // (config.kv_bytes_per_token(dtype_bytes) * block_size)

    def build(self, plan: list[Chunk], cache: KVCache) -> Batch:
        size, device = self.block_size, self.model.device
        singles, chunks = split(plan)
        tokens, positions, slots, sample = [], [], [], []
        for c in singles + chunks:
            table = cache.table(c.request.id)
            if c.samples:
                sample.append(len(tokens) + c.count - 1)
            tokens += c.request.tokens[c.start : c.end]
            positions += range(c.start, c.end)
            slots += [table[p // size] * size + p % size for p in range(c.start, c.end)]

        def blocks(c: Chunk) -> list[int]:
            return cache.table(c.request.id)[: cache.blocks_for(c.end)]

        width = max((cache.blocks_for(c.end) for c in singles), default=0)
        tables = [t + [0] * (width - len(t)) for t in map(blocks, singles)]
        lengths = [c.end for c in singles]
        chunk_blocks = [blocks(c) for c in chunks]

        # A transfer to the GPU costs about the same whatever its size, so make only one.
        lists = [tokens, positions, slots, sample, [*chain(*tables)], lengths, *chunk_blocks]
        packed = torch.tensor([*chain(*lists)], dtype=torch.int32).to(device)
        tokens, positions, slots, sample, tables, lengths, *chunk_blocks = packed.split(
            [len(x) for x in lists]
        )

        prompt_chunks, begin = [], len(singles)
        for c, table in zip(chunks, chunk_blocks, strict=True):
            context = torch.arange(len(table) * size, device=device)
            causal = context <= torch.arange(c.start, c.end, device=device)[:, None]
            prompt_chunks.append(
                PromptChunk(
                    begin=begin,
                    end=begin + c.count,
                    blocks=table,
                    mask=causal.repeat(self.model.config.queries_per_kv_head, 1),
                )
            )
            begin += c.count
        return Batch(
            tokens=tokens,
            positions=positions,
            slots=slots.long(),
            sample=sample,
            num_decodes=len(singles),
            decodes=DecodeGroup(tables.view(-1, width), lengths) if singles else None,
            chunks=prompt_chunks,
        )

    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, int]:
        logits = self.model.forward(self.build(plan, cache), self.pool, self.decode_attention)
        singles, chunks = split(plan)
        sampled = [c.request for c in singles + chunks if c.samples]
        if not sampled:
            self.sync()
            return {}
        # .tolist() waits for the device, so the step's time includes all of its work.
        chosen = choose(logits, sampled).tolist()
        return {r.id: token for r, token in zip(sampled, chosen, strict=True)}

    def sync(self) -> None:
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.model.device.type == "mps":
            torch.mps.synchronize()

    def restart_clock(self) -> None:
        self._start = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self._start

    def wait_until(self, when: float) -> None:
        time.sleep(max(0.0, when - self.now()))
