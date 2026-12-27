"""Which of several workers should serve a request.

Every worker is a flux server with a GPU and a KV cache of its own. A prompt that starts like an
earlier one is cheap on the worker that served that one, and expensive everywhere else. Sending all
such prompts to the same worker can overload it, though, so the router weighs both.

It only sees requests and answers pass by. What the workers have cached is therefore an estimate.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import takewhile

from .kv_cache import Key, block_key, version_key


class Routing(StrEnum):
    ROUND_ROBIN = "round-robin"
    """Each worker in turn."""
    FEWEST = "fewest-requests"
    """The worker with the fewest unfinished requests."""
    PREFIX = "longest-prefix"
    """The worker that has cached the most of the prompt, and among equals the one with the fewest
    unfinished requests."""
    LEAST_WORK = "least-work"
    """The worker that would have the least left to compute, with what is new in this prompt."""


def prefix_keys(tokens: Sequence[int], size: int, version: str = "") -> list[Key]:
    """One key for every `size` tokens, which also stands for everything before them and for the
    version of the model. Without a tokenizer, the bytes of a text do as well."""
    if isinstance(tokens, bytes):
        tokens = list(tokens)
    keys, key = [], version_key(version) if version else b""
    for end in range(size, len(tokens) + 1, size):
        key = block_key(key, tokens[end - size : end])
        keys.append(key)
    return keys


@dataclass
class Worker:
    """What the router remembers about one worker."""

    remembered: int
    up: bool = True
    unread: dict[int, int] = field(default_factory=dict)
    """Tokens still to be read for each request that has no answer yet."""
    unfinished: set[int] = field(default_factory=set)
    keys: OrderedDict[Key, None] = field(default_factory=OrderedDict)

    def cached(self, keys: Sequence[Key]) -> int:
        return sum(1 for _ in takewhile(self.keys.__contains__, keys))

    def remember(self, keys: Sequence[Key]) -> None:
        for key in reversed(keys):  # the start of a prompt is worth the most, so it is the latest
            self.keys[key] = None
            self.keys.move_to_end(key)
        while len(self.keys) > self.remembered:
            self.keys.popitem(last=False)


class Full(Exception):
    """Every worker that is up has as many requests as it may have."""


class Router:
    def __init__(
        self,
        workers: int,
        routing: Routing = Routing.LEAST_WORK,
        *,
        key_tokens: int = 64,
        cache_tokens: int = 262_144,
        answering_tokens: int = 64,
        most_each: int | None = None,
    ) -> None:
        """`answering_tokens` is how much prompt would slow a worker down as much as one more
        request that is being answered. `most_each` is how many unfinished requests a worker may
        have, because whoever waits behind too many others is better told so at once."""
        self.workers = [Worker(cache_tokens // key_tokens) for _ in range(workers)]
        self.routing, self.key_tokens = routing, key_tokens
        self.answering_tokens = answering_tokens
        self.most_each = most_each
        self.turn = 0

    def choose(
        self, request_id: int, keys: Sequence[Key], tokens: int, begun: bool = False
    ) -> int | None:
        """Pick a worker for a prompt of so many tokens, and note that it got it. None if all are
        down. Raises Full if none has room, but not for a request that has `begun` elsewhere."""
        new = [tokens - self.key_tokens * worker.cached(keys) for worker in self.workers]

        def rank(i: int) -> tuple[float, ...]:
            worker = self.workers[i]
            busy = len(worker.unfinished)
            after_last = (i - self.turn) % len(self.workers)
            match self.routing:
                case Routing.ROUND_ROBIN:
                    return (after_last,)
                case Routing.FEWEST:
                    return busy, after_last
                case Routing.PREFIX:
                    return new[i], busy, after_last
            answering = busy - len(worker.unread)
            work = sum(worker.unread.values()) + self.answering_tokens * answering
            return work + new[i], busy, after_last

        up = [i for i, worker in enumerate(self.workers) if worker.up]
        if not up:
            return None
        if self.most_each is not None and not begun:
            up = [i for i in up if len(self.workers[i].unfinished) < self.most_each]
            if not up:
                raise Full
        chosen = min(up, key=rank)
        self.turn = chosen + 1
        worker = self.workers[chosen]
        worker.unread[request_id] = new[chosen]
        worker.unfinished.add(request_id)
        worker.remember(keys)
        return chosen

    def answering(self, chosen: int, request_id: int) -> None:
        """The first token has arrived."""
        self.workers[chosen].unread.pop(request_id, None)

    def finished(self, chosen: int, request_id: int) -> None:
        self.answering(chosen, request_id)
        self.workers[chosen].unfinished.discard(request_id)

    def set_up(self, i: int, up: bool) -> None:
        """A worker that comes back may have been restarted, so nothing is assumed to be cached."""
        worker = self.workers[i]
        if up and not worker.up:
            worker.keys.clear()
        worker.up = up
