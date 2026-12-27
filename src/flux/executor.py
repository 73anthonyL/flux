"""Runs a planned step, either on a real model or on a simulated clock."""

from __future__ import annotations

import random
import time
from itertools import chain, islice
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


def rows(chunk: Chunk) -> range:
    """The history lengths of a decode and its guesses, which each become a row of the batch.

    All of them read the same blocks. The tokens of a step are written before any are read, so a
    guess sees the guesses before it, and its own length hides the ones after it.
    """
    return range(chunk.end, chunk.end + len(chunk.draft) + 1)


def step_shape(plan: list[Chunk], block_size: int) -> StepShape:
    def padded(tokens: int) -> int:
        return -(-tokens // block_size) * block_size

    singles, chunks = split(plan)
    histories = [n for c in singles for n in rows(c)]
    return StepShape(
        decodes=len(histories),
        decode_context=max(map(padded, histories), default=0),
        decode_entries=sum(histories),
        chunks=tuple((c.count, padded(c.end)) for c in chunks),
        samples=sum(1 + len(c.draft) for c in plan if c.samples),
    )


class Executor(Protocol):
    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, list[int]]:
        """Run the step. For each request that reached its last token, return the token chosen
        after that one and after each of its guesses."""
        ...

    def now(self) -> float: ...

    def wait_until(self, when: float) -> None: ...


class SimExecutor:
    """Advances a virtual clock by the predicted step time. Token values are meaningless."""

    def __init__(self, cost: CostModel) -> None:
        self.cost = cost
        self.clock = 0.0

    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, list[int]]:
        self.clock += self.cost.step_time(step_shape(plan, cache.block_size))
        # A distinct token per position keeps outputs from matching each other in the cache. It
        # also means that nothing repeats, so there is never anything to guess.
        return {
            c.request.id: [-(c.request.id * 1_000_003 + n) - 1 for n in rows(c)]
            for c in plan
            if c.samples
        }

    def now(self) -> float:
        return self.clock

    def wait_until(self, when: float) -> None:
        self.clock = max(self.clock, when)


def choose(
    logits: torch.Tensor, requests: list[Request], positions: list[int] | None = None
) -> torch.Tensor:
    """The next token of each request, one row of logits each. `positions` says where each token
    will go, which is the end of the request if left out.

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
    positions = positions or [len(r.tokens) for r in requests]
    draws = column(
        [
            random.Random(f"{r.seed}:{at}").random()
            for r, at in zip(requests, positions, strict=True)
        ]
    )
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
            end = c.end + len(c.draft)
            if c.samples:
                sample += range(len(tokens) + c.count - 1, len(tokens) + end - c.start)
            tokens += [*c.request.tokens[c.start : c.end], *c.draft]
            positions += range(c.start, end)
            slots += [table[p // size] * size + p % size for p in range(c.start, end)]

        def blocks(c: Chunk, length: int) -> list[int]:
            return cache.table(c.request.id)[: cache.blocks_for(length)]

        lengths = [n for c in singles for n in rows(c)]
        width = cache.blocks_for(max(lengths, default=0))
        tables = [blocks(c, n) for c in singles for n in rows(c)]
        tables = [t + [0] * (width - len(t)) for t in tables]
        chunk_blocks = [blocks(c, c.end) for c in chunks]
        num_decodes = len(lengths)

        # A transfer to the GPU costs about the same whatever its size, so make only one.
        lists = [tokens, positions, slots, sample, [*chain(*tables)], lengths, *chunk_blocks]
        packed = torch.tensor([*chain(*lists)], dtype=torch.int32).to(device)
        tokens, positions, slots, sample, tables, lengths, *chunk_blocks = packed.split(
            [len(x) for x in lists]
        )

        prompt_chunks, begin = [], num_decodes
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
            num_decodes=num_decodes,
            decodes=DecodeGroup(tables.view(-1, width), lengths) if singles else None,
            chunks=prompt_chunks,
        )

    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, list[int]]:
        logits = self.model.forward(self.build(plan, cache), self.pool, self.decode_attention)
        singles, chunks = split(plan)
        sampling = [c for c in singles + chunks if c.samples]
        if not sampling:
            self.sync()
            return {}
        requests = [c.request for c in sampling for _ in rows(c)]
        # .tolist() waits for the device, so the step's time includes all of its work.
        chosen = choose(logits, requests, [n for c in sampling for n in rows(c)]).tolist()
        following = iter(chosen)
        return {c.request.id: list(islice(following, len(rows(c)))) for c in sampling}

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
