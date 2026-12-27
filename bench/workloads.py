"""The workloads every system is measured on, simulated or real."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from flux.metrics import Target
from flux.scheduler import Request
from flux.workload import (
    AgentConfig,
    FollowUp,
    Lengths,
    Recorded,
    agents,
    chat,
    read_azure_trace,
    replay,
)

TARGET = Target(ttft=2.0, gap_p99=0.2)

CHAT = {"prompts": Lengths(300, 0.9, 16, 3000), "outputs": Lengths(150, 0.7, 8, 800)}
WORKLOADS: dict[str, dict | AgentConfig] = {
    "chat-light": {"rate": 1.0, "count": 200, **CHAT},
    "chat-heavy": {"rate": 4.0, "count": 400, **CHAT},
    "chat-shared-prompt": {"rate": 3.0, "count": 300, "shared_prefix": 1024, **CHAT},
    "agents": AgentConfig(
        sessions=60,
        rate=0.5,
        turns=8,
        system_prompt=1500,
        task=Lengths(300, 0.5, 50, 1500),
        tool_result=Lengths(300, 1.0, 20, 2000),
        outputs=Lengths(80, 0.6, 10, 400),
        tool_seconds=5.0,
    ),
    "smoke": {"rate": 4.0, "count": 12, "prompts": Lengths(60, 0.5, 8, 200),
              "outputs": Lengths(20, 0.5, 4, 40), "shared_prefix": 64},
}  # fmt: skip


# Real traffic: one hour of two LLM services in Azure, November 2023. Published by Microsoft with
# the Splitwise paper (Patel et al., ISCA 2024) under CC-BY 4.0. Lengths and times only, no text.
AZURE = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
    "790921015d50dd6aae7f7e47f39ba0e235ad6b08/data/AzureLLMInferenceTrace_{}.csv"
)
TRACES = {  # name: (file, SHA-256)
    "azure-chat": ("conv", "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"),
    "azure-code": ("code", "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"),
}
TRACE_REQUESTS = 300
"""Requests per run. Seed 0 replays the first ones of the trace, seed 1 the next, and so on."""


def trace(name: str) -> list[Recorded]:
    file, expected = TRACES[name]
    path = Path.home() / ".cache" / "flux" / f"azure_2023_{file}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(AZURE.format(file), timeout=60) as reply:
            path.write_bytes(reply.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        path.unlink()
        raise RuntimeError(f"{name}: the downloaded trace is not the one the results came from")
    return read_azure_trace(path)


def make(
    name: str,
    vocab: int,
    seed: int,
    rate: float | None = None,
    count: int = TRACE_REQUESTS,
) -> tuple[list[Request], FollowUp]:
    """The requests of a workload. `rate` and `count` are for traces; the others have their own."""
    if (name in TRACES) != (rate is not None):
        raise ValueError("a rate is needed for a trace, and only for a trace")
    if name in TRACES:
        window = trace(name)[seed * count : (seed + 1) * count]
        # New tokens at every rate, or an engine that runs several would find the prompts cached.
        tokens = seed * 1_000_000 + round(1000 * rate)
        return replay(window, rate, vocab, tokens), lambda _: None
    spec = WORKLOADS[name]
    if isinstance(spec, AgentConfig):
        return agents(spec, vocab, seed)
    return chat(vocab=vocab, seed=seed, **spec), lambda _: None
