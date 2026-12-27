"""Decides, before every model step, which requests run and how many tokens each gets.

A request always has `tokens` (prompt plus output so far) and `num_computed` (how many of
those are in the KV cache). The gap between them is the work left. Prefill, decode and
recomputation after a preemption are the same thing with different gap sizes:

    gap == 1   decode: one new token goes in, one comes out
    gap > 1    prefill: a token only comes out once the gap closes

A decode may also carry guesses for the tokens after the new one, which the same step checks. See
`speculation.py`.

Recording a step takes two calls. `begin` needs only the plan, and `complete` needs the tokens it
produced. In between, a request ends in a placeholder, which is enough to plan the step after: how
many tokens it gets does not depend on what they are.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

from .kv_cache import KVCache
from .speculation import guess

if TYPE_CHECKING:
    from .constrain import Guide

PENDING = -1
"""Stands for a token that a launched step will produce."""


class Policy(StrEnum):
    STATIC = "static"
    """Fill a batch, run it until every member finishes, then fill the next."""
    PREFILL_FIRST = "prefill_first"
    """Admit new requests as soon as they fit, running their whole prompt in a step of its
    own while everyone else waits."""
    CHUNKED = "chunked"
    """Decodes always run. Prompts are cut into chunks that fill the rest of the budget."""


class Likely(NamedTuple):
    """What the model thought of the token that was chosen, before temperature and rules."""

    logprob: float
    top: list[tuple[int, float]]
    """The likeliest tokens and the logarithms of their probabilities."""


@dataclass(eq=False)
class Request:
    id: int
    prompt: list[int]
    max_new_tokens: int
    arrival: float = 0.0
    stop_tokens: frozenset[int] = frozenset()
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    session: int | None = None
    guide: Guide | None = None
    """Which tokens may follow the output so far, if it has to match a schema."""
    adapter: str | None = None
    """The fine-tuned version of the model that should answer, see adapters.py."""
    begun: tuple[int, ...] = ()
    """The beginning of the output, if another server wrote it before it failed."""
    guess_ahead: bool = True
    """Whether this request may have guesses, if the scheduler makes any."""
    alternatives: int | None = None
    """How many of the likeliest tokens to report for each place. None reports nothing at all."""
    echo: bool = False
    """Whether the client wants its prompt back, and to know the same about its tokens."""

    tokens: list[int] = field(init=False)
    num_computed: int = field(default=0, init=False)
    token_times: list[float] = field(default_factory=list, init=False)
    finished_at: float | None = field(default=None, init=False)
    preemptions: int = field(default=0, init=False)
    cached_tokens: int = field(default=0, init=False)
    """Prompt tokens served from the cache on first admission."""
    lost_tokens: int = field(default=0, init=False)
    """KV entries thrown away by the last preemption."""
    guessed_tokens: int = field(default=0, init=False)
    accepted_tokens: int = field(default=0, init=False)
    likely: dict[int, Likely] = field(default_factory=dict, init=False, repr=False)
    """By the position in `tokens`, if `alternatives` is set. It may hold more than the output, for
    guesses that turned out wrong."""
    seen: dict[tuple[int, ...], int] = field(default_factory=dict, init=False, repr=False)
    indexed: int = field(default=0, init=False)
    """These two belong to `speculation.guess`."""
    closed: bool = field(default=False, init=False)
    """Finished or cancelled. Steps that are still running may contain it; ignore them."""

    def __post_init__(self) -> None:
        if not self.prompt or self.max_new_tokens < 1:
            raise ValueError("a request needs a prompt and at least one new token")
        self.tokens = [*self.prompt, *self.begun]

    @property
    def output(self) -> list[int]:
        end = len(self.tokens) - (self.tokens[-1] == PENDING)
        return self.tokens[len(self.prompt) : end]

    @property
    def judged(self) -> bool:
        """Whether every token of the prompt has to be predicted, so that none can be skipped."""
        return self.echo and self.alternatives is not None

    @property
    def remaining(self) -> int:
        return len(self.tokens) - self.num_computed


@dataclass(frozen=True)
class Chunk:
    """Run `count` tokens of `request` starting at position `start`, and check `draft`."""

    request: Request
    start: int
    count: int
    draft: tuple[int, ...] = ()
    """Guesses for the tokens at `end` and after. Only a decode has any."""
    samples: bool = field(init=False)
    """Whether it reaches the request's last token, so that a new one comes out."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", self.end == len(self.request.tokens))

    @property
    def end(self) -> int:
        return self.start + self.count

    @property
    def echoed(self) -> range:
        """The places of the prompt whose tokens this chunk has to predict."""
        last = min(self.end, len(self.request.prompt) - 1)
        return range(self.start + 1, last + 1) if self.request.judged else range(0)


@dataclass(frozen=True)
class SchedulerConfig:
    max_running: int = 256
    """More only wait, also when there is memory left for them."""
    max_step_tokens: int = 512
    policy: Policy = Policy.CHUNKED
    admission_reserve: float = 0.01
    """Fraction of blocks kept free when admitting, so running requests can grow a little
    before anyone has to be preempted."""
    first_token_target: float | None = None
    """Seconds in which a request wants its first token. If set, requests that can still get it in
    time go before those that cannot. Otherwise a burst makes everyone behind it late as well."""
    draft_tokens: int = 0
    """Most tokens to guess ahead per request and step. 0 turns guessing off."""
    draft_rows: int = 32
    """Decodes plus guesses a step may hold before guessing stops. A GPU runs a few dozen for
    almost the price of one. Beyond that, wrong guesses would slow everyone down."""
    max_adapters: int = 0
    """Different adapters that running requests may have, as many as fit on the GPU."""
    overlap: bool = False
    """Launch each step before the tokens of the step before are known. The GPU then never waits
    for the next plan, but a stop token is noticed one step late."""


PATIENCE = 15
"""A late request goes first after waiting for this many times the target, so that none starves."""


class Scheduler:
    def __init__(self, config: SchedulerConfig, cache: KVCache) -> None:
        if config.max_step_tokens < config.max_running:
            raise ValueError("max_step_tokens must cover one decode token per running request")
        if config.overlap and config.draft_tokens:
            raise ValueError("guessing needs the last token, which overlapping does not wait for")
        self.config = config
        self.cache = cache
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # in admission order; the tail is preempted first
        self.preemptions = 0
        self.recomputed_tokens = 0
        self._filling = False  # static policy only: the current batch is still open

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, request: Request) -> None:
        if self.config.overlap and request.guide:
            raise ValueError("a schema needs the last token, which overlapping does not wait for")
        if request.adapter and not self.config.max_adapters:
            raise ValueError("there is no room for adapters")
        # The final sampled token is never fed back, so it needs no KV slot. A request that
        # fits alone can always finish, which is what guarantees the engine makes progress.
        longest = len(request.prompt) + request.max_new_tokens - 1
        if self.cache.blocks_for(longest) > self.cache.allocator.num_blocks:
            raise ValueError(f"request {request.id} can never fit in the KV cache")
        self.waiting.append(request)

    def cancel(self, request: Request) -> None:
        """Forget a request between steps, for example because its client went away.

        A launched step may still use its blocks. They can be given away all the same, because
        the GPU runs steps in order and is done with them before it starts the next.
        """
        request.closed = True
        if request in self.running:
            self.running.remove(request)
            self.cache.release(request.id)
        elif request in self.waiting:
            self.waiting.remove(request)
            self.cache.forget(request.id)

    def schedule(self, now: float = 0.0, prompt_token_time: float = 0.0) -> list[Chunk]:
        """Plan a step. `prompt_token_time` is what one more token of a prompt costs, in seconds."""
        if self.config.first_token_target is not None and len(self.waiting) > 1:
            self._put_late_ones_last(now, prompt_token_time)
        if self.config.policy is Policy.CHUNKED:
            plan, budget = self._continue_running()
            self._admit(plan, budget)
            return list(plan.values())

        plan: dict[int, Chunk] = {}
        if self.config.policy is Policy.STATIC and not self.running:
            self._filling = True
        if self.config.policy is Policy.PREFILL_FIRST or self._filling:
            # A static batch may take several steps to fill, because one step running every
            # prompt at once would need too much memory. It closes once a step had room left.
            self._filling = self._admit(plan, self.config.max_step_tokens, whole_prompts=True)
        if not plan:
            plan, _ = self._continue_running()
        return list(plan.values())

    def _put_late_ones_last(self, now: float, prompt_token_time: float) -> None:
        target = self.config.first_token_target

        def turn(request: Request) -> tuple[int, float]:
            waited = now - request.arrival
            if request.output or waited > PATIENCE * target:
                return 0, request.arrival
            late = waited + len(request.tokens) * prompt_token_time > target
            return 1 + late, request.arrival

        self.waiting = deque(sorted(self.waiting, key=turn))

    def _continue_running(self) -> tuple[dict[int, Chunk], int]:
        """Give every running request its next tokens, oldest first.

        Only the newest request can be part-way through its prompt: a prompt that does not fit
        the budget uses all of it, so nothing is admitted behind it. That makes admission order
        decode-first already, and means a preemption never hits a request planned earlier in
        this loop.
        """
        plan: dict[int, Chunk] = {}
        budget = self.config.max_step_tokens
        for i, request in enumerate(list(self.running)):
            if request not in self.running:
                break  # preempted to make room for an older one, as is everyone after it
            count = min(request.remaining, budget)
            while not self.cache.grow(request.id, request.num_computed + count):
                victim = self.running[-1]
                assert victim.id not in plan
                self._preempt(victim)
                if victim is request:
                    return plan, budget
            draft = self._draft(request, budget, after=len(self.running) - i - 1)
            plan[request.id] = Chunk(request, request.num_computed, count, draft)
            budget -= count + len(draft)
        return plan, budget

    def _draft(self, request: Request, budget: int, after: int) -> tuple[int, ...]:
        """Guess ahead, using only room that the `after` requests planned next do not need."""
        if not self.config.draft_tokens or not request.guess_ahead or request.remaining > 1:
            return ()
        used = self.config.max_step_tokens - budget
        spare = min(budget, self.config.draft_rows - used) - 1 - after
        left = request.max_new_tokens - len(request.output) - 1  # the last one is not a guess
        count = min(self.config.draft_tokens, spare // (after + 1), left)
        if count <= 0:
            return ()
        draft = guess(request, count)
        # Each of the others may need one new block. A guess is not worth a preemption.
        for n in range(len(draft), 0, -1):
            if self.cache.grow(request.id, len(request.tokens) + n, reserve=after):
                return draft[:n]
        return ()

    def _admit(self, plan: dict[int, Chunk], budget: int, whole_prompts: bool = False) -> bool:
        """First come, first served. Stops at the first request that does not fit.

        Returns whether it was the token budget that stopped it.
        """
        reserve = int(self.config.admission_reserve * self.cache.allocator.num_blocks)
        while self.waiting and len(self.running) < self.config.max_running and budget > 0:
            request = self.waiting[0]
            if self._too_many_adapters(request):
                return False
            cached = self.cache.admit(
                request.id,
                request.tokens,
                reserve if self.running else 0,
                version=request.adapter or "",
                reuse=not request.judged,
            )
            if cached is None:
                return False
            count = len(request.tokens) - cached
            if whole_prompts:
                if count > budget and plan:  # an oversized prompt still runs, but alone
                    self.cache.release(request.id, forget=False)
                    return True
            else:
                count = min(count, budget)
            self.waiting.popleft()
            self.running.append(request)
            if not self.cache.grow(request.id, cached + count):
                raise AssertionError("admission promised blocks that are not there")
            request.num_computed = cached
            if request.preemptions == 0:
                request.cached_tokens = min(cached, len(request.prompt))
            else:
                self.recomputed_tokens += max(0, request.lost_tokens - cached)
            plan[request.id] = Chunk(request, cached, count)
            budget = max(0, budget - count)
        return budget == 0

    def _too_many_adapters(self, request: Request) -> bool:
        used = {r.adapter for r in self.running if r.adapter}
        return len(used | {request.adapter} - {None}) > self.config.max_adapters

    def _preempt(self, request: Request) -> None:
        """Take a request's memory back. It restarts from its tokens, which are kept."""
        self.running.remove(request)
        self.cache.release(request.id, forget=False)
        request.lost_tokens = request.num_computed
        request.num_computed = 0
        request.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(request)

    def begin(self, plan: list[Chunk]) -> None:
        """Record a launched step. The step before it must be complete, so that every token that
        went into this one is known and its full blocks can be published."""
        for chunk in plan:
            request = chunk.request
            if request.closed:
                continue
            request.num_computed = chunk.end
            self.cache.commit(request.id, request.tokens, chunk.end)
            if chunk.samples:
                request.tokens.append(PENDING)
                if len(request.tokens) == len(request.prompt) + request.max_new_tokens:
                    # Whatever the last token is, nothing comes after it.
                    self.running.remove(request)
                    self.cache.release(request.id)

    def complete(
        self, plan: list[Chunk], sampled: dict[int, list[int]], now: float
    ) -> list[Request]:
        """Record the tokens of a step. `sampled` maps a request's id to the token that follows
        its last one, and the token that follows each guess if the guesses before it are right."""
        finished = []
        for chunk in plan:
            request = chunk.request
            if request.closed or not chunk.samples:
                continue
            request.tokens.pop()  # the placeholder
            for token, guessed in zip(sampled[request.id], [*chunk.draft, None], strict=True):
                request.tokens.append(token)
                request.token_times.append(now)
                enough = len(request.output) >= request.max_new_tokens
                done = enough or token in request.stop_tokens
                if done or token != guessed:
                    break
            if chunk.draft:
                # KV entries of wrong guesses stay behind and are overwritten by the next step.
                accepted = len(request.tokens) - 1 - chunk.end
                request.guessed_tokens += len(chunk.draft)
                request.accepted_tokens += accepted
                request.num_computed += accepted
                self.cache.commit(request.id, request.tokens, request.num_computed)
            if done:
                request.finished_at = now
                self.cancel(request)
                finished.append(request)
        return finished
