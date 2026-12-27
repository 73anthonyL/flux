"""The serving loop: take arrivals, plan a step, run it, record what happened.

With `overlap`, the next step is planned and launched while the GPU still runs the one before:

    in turn       plan 1, launch 1, wait 1, plan 2, launch 2, wait 2, ...
    overlapped    plan 1, launch 1, plan 2, launch 2, wait 1, plan 3, launch 3, wait 2, ...
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .cost_model import StepShape
from .executor import Executor, Wait, step_shape
from .kv_cache import KVCache
from .scheduler import Chunk, Request, Scheduler, SchedulerConfig


@dataclass(frozen=True)
class StepRecord:
    shape: StepShape
    start: float
    duration: float  # until its tokens arrived, not counting time spent on the step before
    planning: float  # wall-clock time spent in Python deciding and bookkeeping
    running: int
    waiting: int
    free_blocks: int


@dataclass(frozen=True)
class Launched:
    plan: list[Chunk]
    shape: StepShape
    start: float
    planning: float
    wait: Wait


@dataclass
class Run:
    requests: list[Request] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    preemptions: int = 0
    recomputed_tokens: int = 0
    evictions: int = 0


SMOOTHING = 0.2
"""The weight of the latest step in the running average of what prompts cost."""


class Engine:
    def __init__(self, executor: Executor, cache: KVCache, config: SchedulerConfig) -> None:
        self.executor = executor
        self.cache = cache
        self.scheduler = Scheduler(config, cache)
        self._launched: deque[Launched] = deque()  # at most two, oldest first
        self._last_end = 0.0
        self._prompt_token_time = 0.0  # seconds, measured in the latest steps full of prompts

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work or bool(self._launched)

    def step(self) -> tuple[StepRecord | None, list[Request]]:
        """Launch one model step, and wait for it or, if steps overlap, for the one before.

        Returns what happened in the step it waited for and which requests that one finished.
        """
        clock = time.perf_counter()
        plan = self.scheduler.schedule(self.executor.now(), self._prompt_token_time)
        planning = time.perf_counter() - clock
        if plan:
            shape = step_shape(plan, self.cache.block_size, self.cache.tokens_to_copy)
            start = self.executor.now()
            wait = self.executor.launch(plan, self.cache)
            self._launched.append(Launched(plan, shape, start, planning, wait))
        elif not self._launched:
            raise RuntimeError("scheduler planned nothing")

        result: tuple[StepRecord | None, list[Request]] = (None, [])
        if len(self._launched) > 1 or not plan:
            result = self._finish_oldest()
        if plan:
            self.scheduler.begin(plan)
            if not self.scheduler.config.overlap:
                result = self._finish_oldest()
        return result

    def _finish_oldest(self) -> tuple[StepRecord, list[Request]]:
        step = self._launched.popleft()
        sampled = step.wait()
        end = self.executor.now()
        clock = time.perf_counter()
        finished = self.scheduler.complete(step.plan, sampled, end)
        start = max(step.start, self._last_end)
        self._last_end = end
        prompt_tokens = sum(tokens for tokens, _ in step.shape.chunks)
        if 2 * prompt_tokens > self.scheduler.config.max_step_tokens:
            latest = (end - start) / prompt_tokens
            self._prompt_token_time += (latest - self._prompt_token_time) * (
                SMOOTHING if self._prompt_token_time else 1
            )
        record = StepRecord(
            shape=step.shape,
            start=start,
            duration=end - start,
            planning=step.planning + time.perf_counter() - clock,
            running=len(self.scheduler.running),
            waiting=len(self.scheduler.waiting),
            free_blocks=self.cache.allocator.num_free,
        )
        return record, finished

    def run(
        self,
        requests: Iterable[Request],
        on_finish: Callable[[Request], Request | None] = lambda _: None,
    ) -> Run:
        """Serve every request. `on_finish` may return a follow-up, such as an agent's next turn."""
        order = itertools.count()
        arrivals = [(r.arrival, next(order), r) for r in requests]
        heapq.heapify(arrivals)
        result = Run()
        while arrivals or self.has_work:
            if not self.has_work:
                self.executor.wait_until(arrivals[0][0])
            while arrivals and arrivals[0][0] <= self.executor.now():
                self.scheduler.add(heapq.heappop(arrivals)[2])

            record, finished = self.step()
            if record is not None:
                result.steps.append(record)
            for request in finished:
                result.requests.append(request)
                follow_up = on_finish(request)
                if follow_up is not None:
                    heapq.heappush(arrivals, (follow_up.arrival, next(order), follow_up))
        result.preemptions = self.scheduler.preemptions
        result.recomputed_tokens = self.scheduler.recomputed_tokens
        result.evictions = self.cache.allocator.evictions
        return result
