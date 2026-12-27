"""Runs a planned step, either on a real model or on a simulated clock."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from itertools import chain, islice

import torch

from .config import ModelConfig
from .constrain import allowed
from .cost_model import CostModel, StepShape
from .graphs import DecodeGraphs, Work
from .kv_cache import KVCache
from .model import Batch, DecodeGroup, KVPool, PromptChunk, Qwen2
from .paged_attention import DecodeAttention, best_attention
from .scheduler import PENDING, Chunk, Request

Wait = Callable[[], dict[int, list[int]]]
"""Waits for a launched step. For each request that reached its last token, returns the token chosen
after that one and after each of its guesses."""


def split(plan: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    return [c for c in plan if c.count == 1], [c for c in plan if c.count > 1]


def rows(chunk: Chunk) -> range:
    """The history lengths of a decode and its guesses, which each become a row of the batch.

    All of them read the same blocks. The tokens of a step are written before any are read, so a
    guess sees the guesses before it, and its own length hides the ones after it.
    """
    return range(chunk.end, chunk.end + len(chunk.draft) + 1)


def step_shape(plan: list[Chunk], block_size: int, copied: int = 0) -> StepShape:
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
        copied=copied,
    )


class Executor:
    def launch(self, plan: list[Chunk], cache: KVCache) -> Wait:
        """Start a step. A request may end in a token that the step launched before this one is
        still computing, as long as nothing else was launched in between."""
        raise NotImplementedError

    def run(self, plan: list[Chunk], cache: KVCache) -> dict[int, list[int]]:
        return self.launch(plan, cache)()

    def now(self) -> float:
        raise NotImplementedError

    def wait_until(self, when: float) -> None:
        raise NotImplementedError


class SimExecutor(Executor):
    """Advances a virtual clock by the predicted step time. Token values are meaningless."""

    def __init__(self, cost: CostModel) -> None:
        self.cost = cost
        self.clock = 0.0
        self.busy_until = 0.0

    def launch(self, plan: list[Chunk], cache: KVCache) -> Wait:
        shape = step_shape(plan, cache.block_size, cache.tokens_to_copy)
        duration = self.cost.step_time(shape)
        if cache.main_memory is not None:
            cache.main_memory.take()
        ready = self.busy_until = max(self.busy_until, self.clock) + duration
        # A distinct token per position keeps outputs from matching each other in the cache. It
        # also means that nothing repeats, so there is never anything to guess.
        tokens = {
            c.request.id: [-(c.request.id * 1_000_003 + n) - 1 for n in rows(c)]
            for c in plan
            if c.samples
        }

        def wait() -> dict[int, list[int]]:
            self.wait_until(ready)
            return tokens

        return wait

    def now(self) -> float:
        return self.clock

    def wait_until(self, when: float) -> None:
        self.clock = max(self.clock, when)


def upload(values: list, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Copy to the device. An ordinary copy to an NVIDIA GPU first waits for all earlier work, which
    would undo overlapping. One from pinned memory takes its place in the queue instead."""
    if device.type == "cuda":
        return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)
    return torch.tensor(values, dtype=dtype, device=device)


def constrain(logits: torch.Tensor, sampling: list[Chunk]) -> torch.Tensor:
    """Rule out the tokens that would break the schema of a request, given the text before them."""
    places = []
    for c in sampling:
        r = c.request
        room = len(r.prompt) + r.max_new_tokens - len(r.tokens)
        places += r.guide.places(r.tokens, c.draft, room) if r.guide else [None] * len(rows(c))
    if not any(places):
        return logits
    return logits.masked_fill(~allowed(places), float("-inf"))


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
        return upload(values, torch.float32, logits.device)[:, None]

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


class TorchExecutor(Executor):
    def __init__(
        self,
        model: Qwen2,
        num_blocks: int,
        block_size: int,
        decode_attention: DecodeAttention | None = None,
        record: Callable[[Work], Work] | None = None,
        num_slots: int = 0,
    ) -> None:
        """`record` turns the work of a step into something that repeats it, see graphs.py.
        `num_slots` blocks fit into main memory, as many as `cache.main_memory` has."""
        self.model = model
        self.decode_attention = decode_attention or best_attention(
            model.config, block_size, model.device, model.dtype
        )
        blocks = num_blocks + bool(record)
        self.pool = KVPool(model.config, blocks, block_size, model.dtype, model.device)
        self.slots = Slots(self.pool, num_slots) if num_slots else None
        self.graphs = (
            DecodeGraphs(model, self.pool, num_blocks, self.decode_attention, record)
            if record
            else None
        )
        self.block_size = block_size
        self._latest: dict[int, int] = {}  # request -> its row in `_chosen`
        self._chosen: torch.Tensor | None = None  # tokens of the latest step, on the device
        self.restart_clock()

    @staticmethod
    def blocks_that_fit(config: ModelConfig, block_size: int, bytes_: int, dtype_bytes: int) -> int:
        return bytes_ // (config.kv_bytes_per_token(dtype_bytes) * block_size)

    def build(self, plan: list[Chunk], cache: KVCache) -> Batch:
        size, device = self.block_size, self.model.device
        singles, chunks = split(plan)
        tokens, positions, slots, sample = [], [], [], []
        pending, source = [], []  # where in this step, and from which row of the latest one
        for c in singles + chunks:
            table = cache.table(c.request.id)
            end = c.end + len(c.draft)
            if c.samples:
                sample += range(len(tokens) + c.count - 1, len(tokens) + end - c.start)
            tokens += [*c.request.tokens[c.start : c.end], *c.draft]
            if tokens[-1] == PENDING:
                pending.append(len(tokens) - 1)
                source.append(self._latest[c.request.id])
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
        lists = [tokens, positions, slots, sample, pending, source, [*chain(*tables)], lengths]
        lists += chunk_blocks
        packed = upload([*chain(*lists)], torch.int32, device).split([len(x) for x in lists])
        tokens, positions, slots, sample, pending, source, tables, lengths, *chunk_blocks = packed
        if len(pending):
            tokens[pending] = self._chosen[source]

        prompt_chunks, begin = [], num_decodes
        for c, table in zip(chunks, chunk_blocks, strict=True):
            context = torch.arange(len(table) * size, device=device)
            later = context > torch.arange(c.start, c.end, device=device)[:, None]
            mask = torch.zeros(later.shape, dtype=self.model.dtype, device=device)
            prompt_chunks.append(
                PromptChunk(
                    begin=begin,
                    end=begin + c.count,
                    blocks=table,
                    mask=mask.masked_fill_(later, float("-inf")),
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

    def _upload(self, values: list[int]) -> torch.Tensor:
        return upload(values, torch.int32, self.model.device)

    def record_all(self, most_rows: int) -> None:
        """Record steps of up to this many rows now, because the first of each kind is slow."""
        if self.graphs is not None:
            self.graphs.record_all(self._upload, most_rows)

    def _replay(self, plan: list[Chunk], cache: KVCache) -> torch.Tensor | None:
        """The logits of a recorded step, or None if this one is not of a kind that is recorded."""
        if self.graphs is None or not all(c.count == 1 and c.samples for c in plan):
            return None
        size, tokens, positions, slots, tables, pending = self.block_size, [], [], [], [], {}
        for c in plan:
            table = cache.table(c.request.id)
            if c.request.tokens[c.start] == PENDING:
                pending[len(tokens)] = self._latest[c.request.id]
            tokens += [c.request.tokens[c.start], *c.draft]
            for p in range(c.start, c.end + len(c.draft)):
                positions.append(p)
                slots.append(table[p // size] * size + p % size)
                tables.append(table[: cache.blocks_for(p + 1)])

        def fill_in(tokens: torch.Tensor) -> None:
            if pending:
                where = self._upload([*pending, *pending.values()]).split(len(pending))
                tokens[where[0]] = self._chosen[where[1]]

        return self.graphs.run(tokens, positions, slots, tables, self._upload, fill_in)

    def launch(self, plan: list[Chunk], cache: KVCache) -> Wait:
        if cache.main_memory is not None:
            self.slots.copy(*cache.main_memory.take())
        logits = self._replay(plan, cache)
        if logits is None:
            logits = self.model.forward(self.build(plan, cache), self.pool, self.decode_attention)
        singles, chunks = split(plan)
        sampling = [c for c in singles + chunks if c.samples]
        self._latest = {}
        if not sampling:
            reached = self._mark()
            return lambda: reached() or {}
        logits = constrain(logits, sampling)
        histories = [(c.request, n) for c in sampling for n in rows(c)]
        chosen = choose(logits, [r for r, _ in histories], [n for _, n in histories]).int()
        self._chosen = chosen
        self._latest = {request.id: i for i, (request, _) in enumerate(histories)}
        on_host = chosen.to("cpu", non_blocking=True)
        reached = self._mark()

        def wait() -> dict[int, list[int]]:
            reached()
            following = iter(on_host.tolist())
            return {c.request.id: list(islice(following, len(rows(c)))) for c in sampling}

        return wait

    def _mark(self) -> Callable[[], None]:
        """Mark this point in the device's queue. Calling the result waits until it gets there."""
        if self.model.device.type == "cpu":
            return lambda: None
        cuda = self.model.device.type == "cuda"
        event = torch.cuda.Event() if cuda else torch.mps.event.Event()
        event.record()
        return event.synchronize

    def restart_clock(self) -> None:
        self._start = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self._start

    def wait_until(self, when: float) -> None:
        time.sleep(max(0.0, when - self.now()))
