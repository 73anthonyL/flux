"""Request streams. Everything is seeded, so two systems can be given the same requests."""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .scheduler import Request

FollowUp = Callable[[Request], Request | None]


@dataclass(frozen=True)
class Lengths:
    """Log-normal token counts: mostly short, with a long tail, like real traffic."""

    median: int
    sigma: float
    low: int
    high: int

    def sample(self, rng: np.random.Generator, size: int) -> list[int]:
        raw = rng.lognormal(np.log(self.median), self.sigma, size)
        return np.clip(raw.round().astype(int), self.low, self.high).tolist()


def chat(
    count: int,
    rate: float,
    prompts: Lengths,
    outputs: Lengths,
    vocab: int,
    seed: int,
    shared_prefix: int = 0,
) -> list[Request]:
    """Independent requests with Poisson arrivals, optionally sharing one system prompt."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / rate, count))
    prefix = rng.integers(vocab, size=shared_prefix).tolist()
    return [
        Request(
            id=i,
            prompt=prefix + rng.integers(vocab, size=n).tolist(),
            max_new_tokens=m,
            arrival=float(t),
        )
        for i, (t, n, m) in enumerate(
            zip(arrivals, prompts.sample(rng, count), outputs.sample(rng, count), strict=True)
        )
    ]


@dataclass(frozen=True)
class Recorded:
    """What a trace of real traffic says about one request. It never holds the text."""

    time: float  # seconds since the first request of the trace
    prompt_tokens: int
    output_tokens: int


def read_azure_trace(path: str | Path) -> list[Recorded]:
    """Read a CSV file of Microsoft's AzurePublicDataset, LLM inference traces of 2023."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    # Seven decimals, one more than Python's datetime can hold.
    times = [datetime.fromisoformat(row["TIMESTAMP"][:26]) for row in rows]
    return [
        Recorded(
            (time - times[0]).total_seconds(),
            int(row["ContextTokens"]),
            int(row["GeneratedTokens"]),
        )
        for time, row in zip(times, rows, strict=True)
    ]


def replay(window: Sequence[Recorded], rate: float, vocab: int, seed: int) -> list[Request]:
    """Recorded requests with their real lengths and order, at `rate` requests per second.

    All gaps are stretched by the same factor, so bursts stay bursts. The tokens are random,
    because a trace does not say what they were. That also means that nothing is shared.
    """
    rng = np.random.default_rng(seed)
    recorded_rate = (len(window) - 1) / (window[-1].time - window[0].time)
    return [
        Request(
            id=i,
            prompt=rng.integers(vocab, size=r.prompt_tokens).tolist(),
            max_new_tokens=r.output_tokens,
            arrival=(r.time - window[0].time) * recorded_rate / rate,
        )
        for i, r in enumerate(window)
    ]


@dataclass(frozen=True)
class AgentConfig:
    sessions: int
    rate: float  # new sessions per second
    turns: int
    system_prompt: int  # tokens shared by every session
    task: Lengths  # tokens unique to a session, in its first prompt
    tool_result: Lengths  # tokens added before each later turn
    outputs: Lengths
    tool_seconds: float  # median tool run time; the spread is log-normal
    tool_sigma: float = 1.0


def agents(config: AgentConfig, vocab: int, seed: int) -> tuple[list[Request], FollowUp]:
    """Agents that call the model, run a tool, and call again with a longer context.

    A session's next request only exists once its previous one has finished, so a slow server
    slows its own load down. That is why this returns a callback and not a fixed list.
    """
    rng = np.random.default_rng(seed)
    system = rng.integers(vocab, size=config.system_prompt).tolist()
    tasks = config.task.sample(rng, config.sessions)
    arrivals = np.cumsum(rng.exponential(1 / config.rate, config.sessions))
    shape = (config.sessions, config.turns)
    results = np.reshape(config.tool_result.sample(rng, shape[0] * shape[1]), shape)
    outputs = np.reshape(config.outputs.sample(rng, shape[0] * shape[1]), shape)
    delays = rng.lognormal(np.log(config.tool_seconds), config.tool_sigma, shape)
    # Each session draws its token values from its own stream, so they do not depend on the
    # order in which sessions happen to finish.
    streams = [np.random.default_rng([seed, i]) for i in range(config.sessions)]

    def request(session: int, turn: int, prompt: list[int], arrival: float) -> Request:
        return Request(
            id=session * config.turns + turn,
            prompt=prompt,
            max_new_tokens=int(outputs[session, turn]),
            arrival=arrival,
            session=session,
        )

    def follow_up(done: Request) -> Request | None:
        session, turn = divmod(done.id, config.turns)
        if turn + 1 == config.turns:
            return None
        result = streams[session].integers(vocab, size=results[session, turn]).tolist()
        arrival = done.finished_at + float(delays[session, turn])
        return request(session, turn + 1, done.tokens + result, arrival)

    first = [
        request(i, 0, system + streams[i].integers(vocab, size=tasks[i]).tolist(), float(t))
        for i, t in enumerate(arrivals)
    ]
    return first, follow_up
