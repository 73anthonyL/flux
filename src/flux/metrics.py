"""What a run looked like from the user's side."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import Run
from .scheduler import Request


def ttft(request: Request) -> float:
    """Time to first token, counted from arrival, so queueing is included."""
    return request.token_times[0] - request.arrival


def gaps(request: Request) -> list[float]:
    """Inter-token latencies: the pauses a user sees while text streams."""
    return np.diff(request.token_times).tolist()


@dataclass(frozen=True)
class Target:
    """Latency a request must meet to count as served well."""

    ttft: float
    gap_p99: float

    def met_by(self, request: Request) -> bool:
        pauses = gaps(request)
        slow = np.percentile(pauses, 99) if pauses else 0.0
        return ttft(request) <= self.ttft and slow <= self.gap_p99


def summarize(run: Run, target: Target | None = None) -> dict[str, float]:
    requests = run.requests
    start = min(r.arrival for r in requests)
    span = max(r.finished_at for r in requests) - start
    first = [ttft(r) for r in requests]
    pauses = [g for r in requests for g in gaps(r)]
    prompt_tokens = sum(len(r.prompt) for r in requests)
    summary = {
        "requests": len(requests),
        "seconds": span,
        "output_tokens_per_s": sum(len(r.output) for r in requests) / span,
        "requests_per_s": len(requests) / span,
        "ttft_p50": float(np.percentile(first, 50)),
        "ttft_p95": float(np.percentile(first, 95)),
        "gap_p50": float(np.percentile(pauses, 50)) if pauses else 0.0,
        "gap_p99": float(np.percentile(pauses, 99)) if pauses else 0.0,
        "cached_prompt_fraction": sum(r.cached_tokens for r in requests) / prompt_tokens,
        "preemptions": run.preemptions,
        "recomputed_tokens": run.recomputed_tokens,
    }
    if guessed := sum(r.guessed_tokens for r in requests):
        accepted = sum(r.accepted_tokens for r in requests)
        summary["accepted_guess_fraction"] = accepted / guessed
        summary["tokens_from_guesses"] = accepted / sum(len(r.output) for r in requests)
    if run.steps:
        summary["mean_decode_batch"] = float(np.mean([s.shape.decodes for s in run.steps]))
        summary["planning_ms_per_step"] = 1e3 * float(np.mean([s.planning for s in run.steps]))
    if target is not None:
        good = sum(target.met_by(r) for r in requests)
        summary["met_target_fraction"] = good / len(requests)
        summary["good_requests_per_s"] = good / span
    sessions: dict[int, list[Request]] = {}
    for r in requests:
        if r.session is not None:
            sessions.setdefault(r.session, []).append(r)
    if sessions:
        lengths = [
            max(r.finished_at for r in turns) - min(r.arrival for r in turns)
            for turns in sessions.values()
        ]
        summary["session_p50"] = float(np.percentile(lengths, 50))
        summary["session_p95"] = float(np.percentile(lengths, 95))
    return summary
