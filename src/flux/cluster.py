"""Several simulated engines behind a router, to compare ways of routing without any GPU."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .engine import Engine, Run
from .routing import Full, Router, prefix_keys
from .scheduler import Request


def simulate(engines: Sequence[Engine], router: Router, requests: Iterable[Request]) -> list[Run]:
    """Serve requests with engines that each have a clock of their own.

    The router only learns what has happened by the time a request arrives.
    """
    runs = [Run() for _ in engines]
    sent: dict[int, tuple[int, Request]] = {}

    def advance(until: float) -> None:
        for engine, run in zip(engines, runs, strict=True):
            while engine.has_work and engine.executor.now() < until:
                record, finished = engine.step()
                if record:
                    run.steps.append(record)
                run.requests += finished

    for request in sorted(requests, key=lambda r: r.arrival):
        advance(request.arrival)
        for i, (worker, earlier) in list(sent.items()):
            if earlier.token_times and earlier.token_times[0] <= request.arrival:
                router.answering(worker, i)
            if earlier.finished_at is not None and earlier.finished_at <= request.arrival:
                router.finished(worker, i)
                del sent[i]
        keys = prefix_keys(request.prompt, router.key_tokens)
        try:
            chosen = router.choose(request.id, keys, len(request.prompt))
        except Full:
            continue  # it never starts
        engine = engines[chosen]
        if not engine.has_work:
            engine.executor.wait_until(request.arrival)
        engine.scheduler.add(request)
        sent[request.id] = chosen, request
    advance(float("inf"))
    return runs
