"""Model shape. Everything the cost model and the KV cache need to know about a model."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

KINDS = ("qwen2", "qwen3", "llama")
UNCHANGED = {
    "hidden_act": "silu",
    "use_sliding_window": False,
    "attention_bias": False,
    "mlp_bias": False,
}


@dataclass(frozen=True)
class RopeScaling:
    """How Llama 3.1 and later stretch the slow rotations to reach longer texts."""

    factor: float
    low_freq_factor: float
    high_freq_factor: float
    original_max_position_embeddings: int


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
    qkv_bias: bool = True
    qk_norm: bool = False  # Qwen3 normalizes each query and key
    own_head_dim: int | None = None  # if it is not the hidden size over the number of heads
    rope_scaling: RopeScaling | None = None

    def __post_init__(self) -> None:
        if self.own_head_dim is None and self.hidden_size % (self.num_heads * self.gpus):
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
        return self.own_head_dim or self.hidden_size // (self.num_heads * self.gpus)

    @property
    def queries_per_kv_head(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def block_params(self) -> int:
        """Weights each token is multiplied by in the transformer blocks (no norms, biases)."""
        d = self.hidden_size
        q, kv = (n * self.head_dim for n in (self.num_heads, self.num_kv_heads))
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
        kind = raw["model_type"]
        if kind not in KINDS:
            raise ValueError(f"only {', '.join(KINDS)} are supported, got {kind}")
        # Settings that would change the results, and that flux does not have.
        for name, value in UNCHANGED.items():
            if raw.get(name, value) != value:
                raise ValueError(f"{name}={raw[name]} is not supported")
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type not in ("default", "llama3"):
            raise ValueError(f"rope_type={rope_type} is not supported")
        scaled = rope_type == "llama3"
        head = raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"]
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            intermediate_size=raw["intermediate_size"],
            rope_theta=float(raw.get("rope_theta") or rope["rope_theta"]),
            rms_norm_eps=raw["rms_norm_eps"],
            tie_word_embeddings=raw["tie_word_embeddings"],
            qkv_bias=kind == "qwen2",
            qk_norm=kind == "qwen3",
            own_head_dim=head if head * raw["num_attention_heads"] != raw["hidden_size"] else None,
            rope_scaling=RopeScaling(**{f.name: rope[f.name] for f in fields(RopeScaling)})
            if scaled
            else None,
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


FILES = ("*.json", "*.jinja", "*.safetensors")
"""What flux reads of a model. Many also come in formats for other programs."""


def find_model(name: str) -> tuple[Path, str]:
    """Where a model is, and what clients call it. It is a directory, or else a name on Hugging Face
    such as Qwen/Qwen2.5-0.5B-Instruct, which is downloaded the first time."""
    folder = Path(name)
    if folder.is_dir():
        return folder, folder.resolve().name
    if folder.is_absolute() or name.startswith(".") or name.count("/") != 1:
        raise FileNotFoundError(f"{name} is not a directory, and not a name like Qwen/Qwen3-0.6B")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=[*FILES])), name
