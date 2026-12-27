"""Predicts how long a step takes from its shape and four hardware constants.

Each part of a step is limited either by arithmetic or by memory traffic, whichever takes
longer (the roofline model):

    time = max(flops / compute_rate, bytes / memory_rate)

Decoding a few requests multiplies the weights by very few tokens, so reading the weights
dominates and extra requests are almost free. Prefilling multiplies the same weights by
hundreds of tokens, so arithmetic dominates.

Attention of a prompt chunk gets an arithmetic rate of its own. It multiplies every new token with
its whole history, and on a T4 it does that about nine times slower than a plain matrix product.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .config import ModelConfig


@dataclass(frozen=True)
class StepShape:
    """The only facts about a step that the model uses."""

    decodes: int
    decode_context: int  # longest history among them, in tokens, padded to whole blocks
    decode_entries: int  # sum of their histories, in tokens
    chunks: tuple[tuple[int, int], ...]  # (tokens, context) of each prompt chunk
    samples: int
    copied: int = 0  # tokens whose KV entries came from main memory or went there

    @property
    def tokens(self) -> int:
        return self.decodes + sum(n for n, _ in self.chunks)


@dataclass(frozen=True)
class Hardware:
    compute: float  # achievable FLOP/s
    memory: float  # achievable bytes/s
    step_overhead: float  # seconds per step, whatever is in it
    chunk_overhead: float  # extra seconds per prompt chunk, which gets its own attention calls
    attention: float | None = None  # FLOP/s of prompt attention; the same as `compute` if None
    link: float = 12e9  # bytes/s between the GPU and main memory, a guess for PCIe 3.0 x16
    # Adding up what several GPUs computed, also guesses: seconds per sum, and bytes/s.
    sum_overhead: float = 50e-6
    sum_rate: float = 5e9


T4_DATASHEET = Hardware(compute=65e12, memory=320e9, step_overhead=0.0, chunk_overhead=0.0)

# The efficiency factors and overheads are
# guesses until bench/calibrate.py has been run on a real T4.
T4_GUESS = Hardware(
    compute=0.4 * 65e12, memory=0.7 * 320e9, step_overhead=4e-3, chunk_overhead=2e-3
)


class CostModel:
    def __init__(
        self,
        config: ModelConfig,
        hardware: Hardware,
        in_place: bool = True,
        dtype_bytes: int = 2,
    ) -> None:
        self.config = config
        self.hardware = hardware
        self.in_place = in_place  # decode attention reads the history once, without padding
        self.dtype_bytes = dtype_bytes

    def work(self, step: StepShape) -> dict[str, list[tuple[float, float]]]:
        """(flops, bytes of memory traffic) for each part of the step, independent of hardware."""
        c = self.config

        def weights(params: int, tokens: int) -> list[tuple[float, float]]:
            return [(2 * params * tokens, params * self.dtype_bytes)] if tokens else []

        def attention(pairs: int, kv_tokens: int, passes: int) -> tuple[float, float]:
            # Scores plus weighted sum: 2 multiply-adds per query, key and channel.
            flops = 4 * c.num_layers * c.num_heads * c.head_dim * pairs
            return flops, passes * kv_tokens * c.kv_bytes_per_token(self.dtype_bytes)

        # Copying first means the history is read, written, and read again, and every request
        # is padded to the longest one.
        padded = step.decodes * step.decode_context
        entries, passes = (step.decode_entries, 1) if self.in_place else (padded, 3)
        return {
            "blocks": weights(c.block_params, step.tokens),
            "head": weights(c.head_params, step.samples),
            "decode_attention": [attention(entries, entries, passes)],
            "chunk_attention": [attention(n * context, context, 3) for n, context in step.chunks],
        }

    def breakdown(self, step: StepShape) -> dict[str, float]:
        """Seconds per part of the step."""
        hw = self.hardware
        rates = {"chunk_attention": hw.attention or hw.compute}
        parts = {
            name: sum(
                max(flops / rates.get(name, hw.compute), traffic / hw.memory)
                for flops, traffic in work
            )
            for name, work in self.work(step).items()
        }
        parts["copies"] = step.copied * self.config.kv_bytes_per_token(self.dtype_bytes) / hw.link
        if self.config.gpus > 1:
            size = step.tokens * self.config.hidden_size * self.dtype_bytes
            parts["sums"] = 2 * self.config.num_layers * (hw.sum_overhead + size / hw.sum_rate)
        return parts | {"overhead": hw.step_overhead + hw.chunk_overhead * len(step.chunks)}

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
        entries = step.decode_entries + sum(context for _, context in step.chunks)
        return 1.0, step.tokens, entries

    def step_time(self, step: StepShape) -> float:
        return float(np.dot(self.weights, self.features(step)))


def relative_errors(
    model: CostModel | LinearModel, steps: Sequence[StepShape], measured: Sequence[float]
) -> np.ndarray:
    predicted = np.array([model.step_time(s) for s in steps])
    return predicted / np.asarray(measured) - 1


def fit(
    config: ModelConfig,
    compute: float,
    memory: float,
    steps: Sequence[StepShape],
    measured: Sequence[float],
    in_place: bool = True,
) -> Hardware:
    """Fit the two overheads and the rate of prompt attention, given compute and memory rates that
    were measured on their own.

    Fitting everything from step times does not work. Reading the weights costs the same in every
    small step, and so does a fixed overhead, so slow memory and high overhead look identical
    unless the memory rate is known from somewhere else. Prompt attention can be told apart,
    because nothing else grows with the new tokens times their history.
    """
    model = CostModel(config, Hardware(compute, memory, 0.0, 0.0), in_place)
    parts = [model.breakdown(s) for s in steps]
    # Beyond about ten tokens, arithmetic limits prompt attention, so its memory traffic is ignored.
    known = [sum(p.values()) - p["chunk_attention"] for p in parts]
    measured = np.asarray(measured)
    left_over = measured - known
    chunks = [len(s.chunks) for s in steps]
    flops = [sum(f for f, _ in model.work(s)["chunk_attention"]) for s in steps]
    weight = 1 / measured  # least squares on relative error
    features = np.stack([np.ones(len(steps)), chunks, flops], axis=1) * weight[:, None]
    size = np.linalg.norm(features, axis=0)
    size[size == 0] = 1.0  # no prompt chunks at all
    found, *_ = np.linalg.lstsq(features / size, left_over * weight, rcond=None)
    step, chunk, per_flop = np.maximum(found / size, 0.0).tolist()
    return Hardware(compute, memory, step, chunk, 1 / per_flop if per_flop else None)
