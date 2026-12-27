"""Runs a planned step, either on a real model or on a simulated clock."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from itertools import chain, islice
from typing import TYPE_CHECKING

import torch

from .adapters import Bank
from .config import ModelConfig
from .constrain import allowed
from .cost_model import CostModel, StepShape
from .graphs import DecodeGraphs, Work
from .invariant import Invariant
from .kv_cache import KVCache
from .model import Batch, Model
from .paged_attention import DecodeAttention
from .scheduler import PENDING, Chunk, Likely, Request
from .worker import NOTHING, Copies, Layout, Worker, upload

if TYPE_CHECKING:
    from .parallel import Followers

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
        samples=sum(c.samples + len(c.draft) + len(c.echoed) for c in plan),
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


ALMOST_ONE = 1 - 2**-24
"""The largest float32 below 1. A draw of 1 would be beyond the last token."""


def choose(
    logits: torch.Tensor, requests: list[Request], positions: list[int] | None = None
) -> torch.Tensor:
    """The next token of each request, one row of logits each. `positions` says where each token
    will go, which is the end of the request if left out.

    Temperature 0 takes the likeliest token. Otherwise the token is drawn from the smallest set
    of likeliest tokens whose probability reaches top_p. The random number depends only on the
    request's seed and the position, so neither batching nor preemption changes an output.

    They do change the rounding. So the draw goes through the tokens in the order of their numbers
    and not from the likeliest down, where two that are nearly equal would trade places.
    """
    greedy = logits.argmax(-1)
    if not any(r.temperature for r in requests):
        return greedy

    def column(values: list[float]) -> torch.Tensor:
        return upload(values, torch.float32, logits.device)[:, None]

    temperature = column([r.temperature for r in requests])
    scaled = logits.float() / torch.where(temperature > 0, temperature, 1.0)
    p = scaled.softmax(-1)
    if any(r.temperature and r.top_p < 1 for r in requests):
        falling, tokens = p.sort(-1, descending=True)
        before = falling.cumsum(-1) - falling  # probability of everything likelier
        # The sum can reach 1 before the last tokens. Without a limit they are kept even so, or
        # the answer would depend on whether another request in the batch has a limit.
        kept = before < column([r.top_p if r.top_p < 1 else 2.0 for r in requests])
        kept[:, 0] = True
        p = p * torch.zeros_like(kept).scatter(-1, tokens, kept)
    positions = positions or [len(r.tokens) for r in requests]
    draws = column(
        [
            min(random.Random(f"{r.seed}:{at}").random(), ALMOST_ONE)
            for r, at in zip(requests, positions, strict=True)
        ]
    )
    reached = p.cumsum(-1)
    drawn = (reached > draws * reached[:, -1:]).int().argmax(-1, keepdim=True)
    return torch.where(temperature > 0, drawn, greedy[:, None])[:, 0]


def choose_invariantly(
    logits: torch.Tensor, requests: list[Request], positions: list[int], rows: int = 32
) -> torch.Tensor:
    """`choose` for so many rows at a time, filled up at the end. The softmax and the sums of the
    probabilities round differently for other numbers of rows, too."""
    chosen = []
    for at in range(0, len(requests), rows):
        part, who, where = (x[at : at + rows] for x in (logits, requests, positions))
        missing = rows - len(who)
        filled = torch.nn.functional.pad(part, (0, 0, 0, missing))
        tokens = choose(filled, who + who[-1:] * missing, where + where[-1:] * missing)
        chosen.append(tokens[: len(who)])
    return torch.cat(chosen)


class TorchExecutor(Executor):
    def __init__(
        self,
        model: Model,
        num_blocks: int,
        block_size: int,
        decode_attention: DecodeAttention | None = None,
        record: Callable[[Work], Work] | None = None,
        num_slots: int = 0,
        others: Followers | None = None,
        bank: Bank | None = None,
    ) -> None:
        """`record` turns the work of a step into something that repeats it, see graphs.py.
        `num_slots` blocks fit into main memory, as many as `cache.main_memory` has. `others` are
        the GPUs with the other shares of the model, see parallel.py. `bank` holds the adapters that
        requests may ask for."""
        if bank and (record or others or isinstance(model.product, Invariant)):
            raise ValueError("adapters need steps that are not recorded, split or batch-invariant")
        if record and others:
            raise ValueError("sums over several GPUs cannot be recorded")
        if record and isinstance(model.product, Invariant):
            raise ValueError("recorded steps are padded, so they are not batch-invariant")
        blocks = num_blocks + bool(record)
        self.worker = Worker(model, blocks, block_size, num_slots, decode_attention, bank)
        self.model, self.pool, self.slots = model, self.worker.pool, self.worker.slots
        self.decode_attention = self.worker.decode_attention
        self.others = others
        if others:
            others.start(blocks, block_size, num_slots)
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

    def lay_out(
        self, plan: list[Chunk], cache: KVCache, saves: Copies = NOTHING, loads: Copies = NOTHING
    ) -> Layout:
        size = self.block_size
        singles, chunks = split(plan)
        tokens, positions, slots, sample, echoed = [], [], [], [], []
        pending, source, adapters = [], [], []
        names = [c.request.adapter for c in plan if c.request.adapter]
        places = self.worker.bank.bring(names) if names else {}
        for c in singles + chunks:
            table = cache.table(c.request.id)
            end = c.end + len(c.draft)
            if c.samples:
                sample += range(len(tokens) + c.count - 1, len(tokens) + end - c.start)
            echoed += [len(tokens) + at - 1 - c.start for at in c.echoed]
            tokens += [*c.request.tokens[c.start : c.end], *c.draft]
            if tokens[-1] == PENDING:
                pending.append(len(tokens) - 1)
                source.append(self._latest[c.request.id])
            positions += range(c.start, end)
            slots += [table[p // size] * size + p % size for p in range(c.start, end)]
            if places:
                adapters += [places.get(c.request.adapter, -1)] * (end - c.start)

        def blocks(c: Chunk, length: int) -> list[int]:
            return cache.table(c.request.id)[: cache.blocks_for(length)]

        lengths = [n for c in singles for n in rows(c)]
        width = cache.blocks_for(max(lengths, default=0))
        tables = [blocks(c, n) for c in singles for n in rows(c)]
        return Layout(
            tokens=tokens,
            positions=positions,
            slots=slots,
            sample=sample + echoed,
            pending=pending,
            source=source,
            tables=[*chain(*(t + [0] * (width - len(t)) for t in tables))],
            lengths=lengths,
            chunks=[(c.start, c.end, blocks(c, c.end)) for c in chunks],
            saves=saves,
            loads=loads,
            adapters=adapters,
        )

    def build(self, plan: list[Chunk], cache: KVCache) -> Batch:
        return self.worker.batch(self.lay_out(plan, cache), self._chosen)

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
        copies = cache.main_memory.take() if cache.main_memory is not None else (NOTHING, NOTHING)
        self.worker.copy(*copies)
        logits = self._replay(plan, cache)
        if logits is None:
            layout = self.lay_out(plan, cache, *copies)
            if self.others:
                self.others.send(layout)
            logits = self.worker.run(layout, self._chosen)
        singles, chunks = split(plan)
        sampling = [c for c in singles + chunks if c.samples]
        self._latest = {}
        echoed = [(c.request, at) for c in singles + chunks for at in c.echoed]
        logits, of_prompts = logits.split([len(logits) - len(echoed), len(echoed)])
        report_prompts = self._logprobs(of_prompts, [r.tokens[at] for r, at in echoed], echoed)
        if not sampling:
            reached = self._mark()
            return lambda: reached() or report_prompts() or {}
        free, logits = logits, constrain(logits, sampling)
        histories = [(c.request, n) for c in sampling for n in rows(c)]
        choose_ = choose_invariantly if self.worker.invariant else choose
        chosen = choose_(logits, [r for r, _ in histories], [n for _, n in histories]).int()
        self._chosen = chosen
        self._latest = {request.id: i for i, (request, _) in enumerate(histories)}
        on_host = chosen.to("cpu", non_blocking=True)
        report = self._logprobs(free, chosen, histories)
        reached = self._mark()

        def wait() -> dict[int, list[int]]:
            reached()
            report_prompts()
            report()
            following = iter(on_host.tolist())
            return {c.request.id: list(islice(following, len(rows(c)))) for c in sampling}

        return wait

    def _logprobs(
        self,
        logits: torch.Tensor,
        chosen: torch.Tensor | list[int],
        places: list[tuple[Request, int]],
    ) -> Callable[[], None]:
        """Work out the logarithms of the probabilities for those who asked: a row of logits, the
        token that came next and its place for each. Calling the result after the step has ended
        hands them over."""
        asked = [(i, r, n) for i, (r, n) in enumerate(places) if r.alternatives is not None]
        if not asked:
            return lambda: None
        chosen = self._upload(chosen) if isinstance(chosen, list) else chosen
        count = max(1, *(r.alternatives for _, r, _ in asked))
        # Row by row if the rounding may not depend on their number, and never very many, because
        # a row of float32 takes 0.6 MB.
        at_once, parts = 1 if self.worker.invariant else 64, []
        for where in self._upload([i for i, _, _ in asked]).split(at_once):
            logprobs = logits[where].float().log_softmax(-1)
            own = logprobs.gather(-1, chosen[where].long()[:, None])
            # On an M1, `topk` takes as long for a prompt as the output matrix, and `max` no time.
            best = logprobs.max(-1, keepdim=True) if count == 1 else logprobs.topk(count)
            parts.append((own[:, 0], *best))
        results = [torch.cat(x).to("cpu", non_blocking=True) for x in zip(*parts, strict=True)]

        def report() -> None:
            rows = zip(asked, *(x.tolist() for x in results), strict=True)
            for (_, request, position), logprob, values, tokens in rows:
                top = zip(tokens, values, strict=True)
                request.likely[position] = Likely(logprob, [*islice(top, request.alternatives)])

        return report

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
