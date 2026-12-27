"""The serving loop: take arrivals, plan a step, run it, record what happened."""

from __future__ import annotations

import heapq
import itertools
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .cost_model import StepShape
from .executor import Executor, step_shape
from .kv_cache import KVCache
from .scheduler import Request, Scheduler, SchedulerConfig


@dataclass(frozen=True)
class StepRecord:
    shape: StepShape
    start: float
    duration: float  # executor time
    planning: float  # wall-clock time spent in Python deciding and bookkeeping
    running: int
    waiting: int
    free_blocks: int


@dataclass
class Run:
    requests: list[Request] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    preemptions: int = 0
    recomputed_tokens: int = 0
    evictions: int = 0


class Engine:
    def __init__(self, executor: Executor, cache: KVCache, config: SchedulerConfig) -> None:
        self.executor = executor
        self.cache = cache
        self.scheduler = Scheduler(config, cache)

    def step(self) -> tuple[StepRecord, list[Request]]:
        """Plan and run one model step. Returns what happened and which requests finished."""
        planning = time.perf_counter()
        plan = self.scheduler.schedule()
        planning = time.perf_counter() - planning
        if not plan:
            raise RuntimeError("scheduler planned nothing")

        start = self.executor.now()
        sampled = self.executor.run(plan, self.cache)
        end = self.executor.now()

        bookkeeping = time.perf_counter()
        shape = step_shape(plan, self.cache.block_size)
        finished = self.scheduler.complete(plan, sampled, end)
        planning += time.perf_counter() - bookkeeping
        record = StepRecord(
            shape=shape,
            start=start,
            duration=end - start,
            planning=planning,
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
        while arrivals or self.scheduler.has_work:
            if not self.scheduler.has_work:
                self.executor.wait_until(arrivals[0][0])
            while arrivals and arrivals[0][0] <= self.executor.now():
                self.scheduler.add(heapq.heappop(arrivals)[2])

            record, finished = self.step()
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
