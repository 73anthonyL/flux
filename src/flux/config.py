"""Model shape. Everything the cost model and the KV cache need to know about a model."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    gpus: int = 1  # the heads and the intermediate size are what each of them has

    def __post_init__(self) -> None:
        if self.hidden_size % (self.num_heads * self.gpus):
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")

    def split(self, gpus: int) -> ModelConfig:
        """What one of several GPUs computes if each takes a share of every layer."""
        sizes = {x: getattr(self, x) for x in ("num_heads", "num_kv_heads", "intermediate_size")}
        for name, size in sizes.items():
            if size % gpus:
                raise ValueError(f"{name} is {size}, which cannot be divided by {gpus}")
        return replace(self, gpus=gpus, **{name: size // gpus for name, size in sizes.items()})

    @property
    def head_dim(self) -> int:
        return self.hidden_size // (self.num_heads * self.gpus)

    @property
    def queries_per_kv_head(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def block_params(self) -> int:
        """Weights each token is multiplied by in the transformer blocks (no norms, biases)."""
        d, q, kv = (
            n * self.head_dim
            for n in (self.num_heads * self.gpus, self.num_heads, self.num_kv_heads)
        )
        attention = d * q + 2 * d * kv + q * d
        return self.num_layers * (attention + 3 * d * self.intermediate_size)

    @property
    def head_params(self) -> int:
        """The output projection, which only runs for positions that produce a token."""
        return self.vocab_size * self.hidden_size

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes

    @classmethod
    def from_hf(cls, path: str | Path) -> ModelConfig:
        raw = json.loads((Path(path) / "config.json").read_text())
        if raw["model_type"] != "qwen2":
            raise ValueError(f"only qwen2 is supported, got {raw['model_type']}")
        theta = raw.get("rope_theta") or raw["rope_parameters"]["rope_theta"]
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            intermediate_size=raw["intermediate_size"],
            rope_theta=float(theta),
            rms_norm_eps=raw["rms_norm_eps"],
            tie_word_embeddings=raw["tie_word_embeddings"],
        )


QWEN2_5_1_5B = ModelConfig(
    vocab_size=151936,
    hidden_size=1536,
    num_layers=28,
    num_heads=12,
    num_kv_heads=2,
    intermediate_size=8960,
    rope_theta=1_000_000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)
