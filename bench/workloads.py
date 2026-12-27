"""The workloads every system is measured on, simulated or real."""

from __future__ import annotations

from flux.metrics import Target
from flux.scheduler import Request
from flux.workload import AgentConfig, FollowUp, Lengths, agents, chat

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


def make(name: str, vocab: int, seed: int) -> tuple[list[Request], FollowUp]:
    spec = WORKLOADS[name]
    if isinstance(spec, AgentConfig):
        return agents(spec, vocab, seed)
    return chat(vocab=vocab, seed=seed, **spec), lambda _: None
