"""What a server counts while it runs, in the text format that Prometheus reads."""

from __future__ import annotations

import threading
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import accumulate
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import Engine, StepRecord
    from .scheduler import Request

FIRST_TOKEN = (0.025, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60)
BETWEEN_TOKENS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 2)


class Histogram:
    def __init__(self, bounds: Sequence[float]) -> None:
        self.bounds, self.counts, self.sum = bounds, [0] * (len(bounds) + 1), 0.0

    def add(self, value: float) -> None:
        self.counts[bisect_left(self.bounds, value)] += 1  # a bound belongs to its own bucket
        self.sum += value


def write(kind: str, name: str, about: str, values: Histogram | float | Mapping) -> Iterable[str]:
    """One metric. A mapping has one value for each set of labels, such as `reason="stop"`."""
    yield f"# HELP {name} {about}"
    yield f"# TYPE {name} {kind}"
    if isinstance(values, Histogram):
        for bound, count in zip([*values.bounds, "+Inf"], accumulate(values.counts), strict=True):
            yield f'{name}_bucket{{le="{bound}"}} {count}'
        yield f"{name}_sum {values.sum}"
        yield f"{name}_count {sum(values.counts)}"
    elif isinstance(values, Mapping):
        yield from (f"{name}{{{labels}}} {value}" for labels, value in values.items())
    else:
        yield f"{name} {values}"


class Monitor:
    """The engine's thread adds to it, and any thread may read it."""

    def __init__(self, engine: Engine) -> None:
        self.engine, self.lock = engine, threading.Lock()
        self.first_token = Histogram(FIRST_TOKEN)
        self.between_tokens = Histogram(BETWEEN_TOKENS)
        self.step_time = Histogram(BETWEEN_TOKENS)
        self.requests: Counter[str] = Counter({'reason="stop"': 0, 'reason="length"': 0})
        self.tokens: Counter[str] = Counter()

    def tokens_arrived(self, request: Request, first: int) -> None:
        """New output tokens of a request, from number `first` on."""
        times = request.token_times
        with self.lock:
            for i in range(first, len(times)):
                if i == 0:
                    if not request.begun:  # otherwise the client has had one for long
                        self.first_token.add(times[0] - request.arrival)
                    self.tokens["prompt"] += len(request.prompt)
                    self.tokens["cached"] += request.cached_tokens
                else:
                    self.between_tokens.add(times[i] - times[i - 1])
            self.tokens["output"] += len(times) - first

    def step_ended(self, record: StepRecord | None, finished: Iterable[Request]) -> None:
        with self.lock:
            if record:
                self.step_time.add(record.duration)
            for request in finished:
                stopped = request.tokens[-1] in request.stop_tokens
                self.requests['reason="stop"' if stopped else 'reason="length"'] += 1
                self.tokens["guessed"] += request.guessed_tokens
                self.tokens["accepted"] += request.accepted_tokens

    def cancelled(self) -> None:
        with self.lock:
            self.requests['reason="cancelled"'] += 1

    def state(self) -> dict:
        """What a page that shows the server needs, several times per second."""
        scheduler = self.engine.scheduler
        with self.lock:
            steps, seconds = sum(self.step_time.counts), self.step_time.sum
            written = self.tokens["output"]
        return {
            "requests": [
                {
                    "id": request.id,
                    "prompt": len(request.prompt),
                    "cached": request.cached_tokens,
                    "read": min(request.num_computed, len(request.prompt)),
                    "written": len(request.output),
                    "limit": request.max_new_tokens,
                }
                for request in [*scheduler.running]
            ],
            "waiting": len(scheduler.waiting),
            "memory": self.engine.cache.allocator.usage(),
            "output_tokens": written,
            "steps": steps,
            "step_seconds": seconds,
        }

    def text(self) -> str:
        scheduler, cache = self.engine.scheduler, self.engine.cache
        blocks, memory = cache.allocator, cache.main_memory
        loaded = memory.loaded * cache.block_size if memory else 0
        tokens = self.tokens
        with self.lock:
            metrics = [
                ("histogram", "time_to_first_token_seconds", "With queueing.", self.first_token),
                ("histogram", "time_between_tokens_seconds", "Per token.", self.between_tokens),
                ("histogram", "step_seconds", "One run of the model.", self.step_time),
                ("counter", "requests_total", "Requests that ended.", self.requests),
                ("counter", "prompt_tokens_total", "Tokens in prompts.", tokens["prompt"]),
                ("counter", "cached_prompt_tokens_total", "Not computed.", tokens["cached"]),
                ("counter", "main_memory_tokens_total", "Copied back to the GPU.", loaded),
                ("counter", "output_tokens_total", "Tokens generated.", tokens["output"]),
                ("counter", "guessed_tokens_total", "Guesses checked.", tokens["guessed"]),
                ("counter", "accepted_tokens_total", "Right guesses.", tokens["accepted"]),
                ("counter", "preemptions_total", "Out of KV blocks.", scheduler.preemptions),
                ("gauge", "requests_running", "Being served.", len(scheduler.running)),
                ("gauge", "requests_waiting", "In the queue.", len(scheduler.waiting)),
                ("gauge", "kv_blocks_free", "Unused or only cached.", blocks.num_free),
                ("gauge", "kv_blocks", "In total.", blocks.num_blocks),
            ]
            lines = [
                line
                for kind, name, about, values in metrics
                for line in write(kind, f"flux_{name}", about, values)
            ]
        return "\n".join(lines) + "\n"
