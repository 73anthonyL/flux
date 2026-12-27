from __future__ import annotations

import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flux.config import ModelConfig
from flux.model import Model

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


def random_model(config: ModelConfig, device: str, dtype: torch.dtype) -> Model:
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
    return Model(config, weights)


def load(model: str, device: str, dtype: torch.dtype) -> Model:
    if model == "random-small":
        return random_model(SMALL, device, dtype)
    return Model.load(Path(model), device, dtype)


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


def compare(
    versions: list[Callable[[], object]], device: str, calls: int, rounds: int = 9
) -> list[float]:
    """Median seconds per call of each version, taking turns so that background load hits all."""
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
    times = np.zeros((rounds + 1, len(versions)))
    for r in range(rounds + 1):
        for i, version in enumerate(versions):
            sync()
            start = time.perf_counter()
            for _ in range(calls):
                version()
            sync()
            times[r, i] = (time.perf_counter() - start) / calls
    return np.median(times[1:], axis=0).tolist()  # the first round is a warm-up


def device_rates(config: ModelConfig, device: str) -> tuple[float, float]:
    """(FLOP/s, bytes/s) this device reaches on simple work: one MLP-sized matrix product, and
    one large copy, which moves every byte twice."""
    weight = torch.randn(
        config.intermediate_size, config.hidden_size, dtype=torch.float16, device=device
    )
    x = torch.randn(1024, config.hidden_size, dtype=torch.float16, device=device)
    a = torch.zeros(64 * 2**20, dtype=torch.float16, device=device)
    b = torch.zeros_like(a)
    product, copy = compare([lambda: F.linear(x, weight), lambda: b.copy_(a)], device, calls=5)
    return 2 * x.shape[0] * weight.numel() / product, 2 * a.numel() * a.element_size() / copy
