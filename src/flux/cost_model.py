"""Predicts how long a step takes from its shape and four hardware constants.

Each part of a step is limited either by arithmetic or by memory traffic, whichever takes
longer (the roofline model):

    time = max(flops / compute_rate, bytes / memory_rate)

Decoding a few requests multiplies the weights by very few tokens, so reading the weights
dominates and extra requests are almost free. Prefilling multiplies the same weights by
hundreds of tokens, so arithmetic dominates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import ModelConfig


@dataclass(frozen=True)
class StepShape:
    """The only facts about a step that the model uses."""

    decodes: int
    decode_context: int  # longest history among them, in tokens, padded to whole blocks
    chunks: tuple[tuple[int, int], ...]  # (tokens, context) of each prompt chunk
    samples: int

    @property
    def tokens(self) -> int:
        return self.decodes + sum(n for n, _ in self.chunks)


@dataclass(frozen=True)
class Hardware:
    compute: float  # achievable FLOP/s
    memory: float  # achievable bytes/s
    step_overhead: float  # seconds per step, whatever is in it
    chunk_overhead: float  # extra seconds per prompt chunk, which gets its own attention calls


T4_DATASHEET = Hardware(compute=65e12, memory=320e9, step_overhead=0.0, chunk_overhead=0.0)

# The efficiency factors and overheads are
# guesses until bench/calibrate.py has been run on a real T4.
T4_GUESS = Hardware(
    compute=0.4 * 65e12, memory=0.7 * 320e9, step_overhead=4e-3, chunk_overhead=2e-3
)


class CostModel:
    def __init__(self, config: ModelConfig, hardware: Hardware, dtype_bytes: int = 2) -> None:
        self.config = config
        self.hardware = hardware
        self.dtype_bytes = dtype_bytes

    def breakdown(self, step: StepShape) -> dict[str, float]:
        """Seconds per part of the step."""
        c, hw = self.config, self.hardware

        def roofline(flops: float, traffic: float) -> float:
            return max(flops / hw.compute, traffic / hw.memory)

        def weights(params: int, tokens: int) -> float:
            return roofline(2 * params * tokens, params * self.dtype_bytes) if tokens else 0.0

        def attention(queries: int, context: int, kv_tokens: int) -> float:
            # Scores plus weighted sum: 2 multiply-adds per query, key and channel.
            flops = 4 * c.num_layers * c.hidden_size * queries * context
            # Gathering blocks reads and writes the history, then attention reads it again.
            traffic = 3 * kv_tokens * c.kv_bytes_per_token(self.dtype_bytes)
            return roofline(flops, traffic)

        return {
            "blocks": weights(c.block_params, step.tokens),
            "head": weights(c.head_params, step.samples),
            "decode_attention": attention(
                step.decodes, step.decode_context, step.decodes * step.decode_context
            ),
            "chunk_attention": sum(attention(n, ctx, ctx) for n, ctx in step.chunks),
            "overhead": hw.step_overhead + hw.chunk_overhead * len(step.chunks),
        }

    def step_time(self, step: StepShape) -> float:
        return sum(self.breakdown(step).values())


class LinearModel:
    """The rival explanation: a fixed cost, plus a cost per token, plus a cost per KV entry.

    It knows nothing about hardware or model shape. If it predicts as well as CostModel, the
    roofline terms are not earning their place.
    """

    def __init__(self, steps: Sequence[StepShape], measured: Sequence[float]) -> None:
        weight = 1 / np.asarray(measured)  # least squares on relative error
        self.weights, *_ = np.linalg.lstsq(
            np.array([self.features(s) for s in steps]) * weight[:, None],
            np.ones(len(steps)),
            rcond=None,
        )

    @staticmethod
    def features(step: StepShape) -> tuple[float, float, float]:
        entries = step.decodes * step.decode_context + sum(context for _, context in step.chunks)
        return 1.0, step.tokens, entries

    def step_time(self, step: StepShape) -> float:
        return float(np.dot(self.weights, self.features(step)))


def relative_errors(
    model: CostModel | LinearModel, steps: Sequence[StepShape], measured: Sequence[float]
) -> np.ndarray:
    predicted = np.array([model.step_time(s) for s in steps])
    return predicted / np.asarray(measured) - 1


def fit(
    config: ModelConfig, start: Hardware, steps: Sequence[StepShape], measured: Sequence[float]
) -> Hardware:
    """Fit the four constants by coordinate search on mean squared log error.

    Log error treats a 10% miss on a 10 ms step and on a 1 s step as equally bad. The search
    is slow but has nothing to tune and cannot diverge.
    """
    target = np.log(np.asarray(measured))

    def loss(hw: Hardware) -> float:
        model = CostModel(config, hw)
        return float(np.mean((np.log([model.step_time(s) for s in steps]) - target) ** 2))

    best, best_loss, factor = start, loss(start), 2.0
    while factor > 1.001:
        improved = False
        for name, value in asdict(best).items():
            for candidate in (value * factor, value / factor):
                trial = replace(best, **{name: candidate})
                trial_loss = loss(trial)
                if trial_loss < best_loss:
                    best, best_loss, improved = trial, trial_loss, True
        if not improved:
            factor = factor**0.5
    return best
