from __future__ import annotations

import platform
import sys
from pathlib import Path

import torch

from flux.config import ModelConfig
from flux.model import Qwen2

SMALL = ModelConfig(
    vocab_size=32_000,
    hidden_size=1024,
    num_layers=12,
    num_heads=16,
    num_kv_heads=4,
    intermediate_size=4096,
    rope_theta=10_000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)


def random_model(config: ModelConfig, device: str, dtype: torch.dtype) -> Qwen2:
    """Untrained weights. Speed depends on shapes, not values, so this is enough for timing."""
    d, kv = config.hidden_size, config.num_kv_heads * config.head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (config.vocab_size, d),
        "model.norm.weight": (d,),
    }
    for i in range(config.num_layers):
        p = f"model.layers.{i}."
        shapes |= {
            p + "input_layernorm.weight": (d,),
            p + "post_attention_layernorm.weight": (d,),
            p + "self_attn.q_proj.weight": (d, d),
            p + "self_attn.q_proj.bias": (d,),
            p + "self_attn.k_proj.weight": (kv, d),
            p + "self_attn.k_proj.bias": (kv,),
            p + "self_attn.v_proj.weight": (kv, d),
            p + "self_attn.v_proj.bias": (kv,),
            p + "self_attn.o_proj.weight": (d, d),
            p + "mlp.gate_proj.weight": (config.intermediate_size, d),
            p + "mlp.up_proj.weight": (config.intermediate_size, d),
            p + "mlp.down_proj.weight": (d, config.intermediate_size),
        }
    torch.manual_seed(0)
    weights = {n: torch.randn(s, device=device, dtype=dtype) * 0.02 for n, s in shapes.items()}
    return Qwen2(config, weights)


def load(model: str, device: str, dtype: torch.dtype) -> Qwen2:
    if model == "random-small":
        return random_model(SMALL, device, dtype)
    return Qwen2.load(Path(model), device, dtype)


def environment(device: str) -> dict[str, str]:
    """What a reader needs to judge or repeat a measurement."""
    name = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
    return {
        "device": device,
        "device_name": name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
