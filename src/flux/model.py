"""Qwen2 forward pass over a mixed batch of decodes and prompt chunks.

Everything except attention treats tokens independently, so all tokens of a step are
packed into one [tokens, hidden] tensor and share one pass over the weights. Only
attention needs to know which request a token belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig


@dataclass(frozen=True)
class DecodeGroup:
    """One token each for several requests, attending to histories of different lengths."""

    blocks: Tensor  # [requests, blocks], short tables padded with block 0
    mask: Tensor  # [requests, 1, 1, context], True where there is history


@dataclass(frozen=True)
class PromptChunk:
    """Several consecutive tokens of one request."""

    begin: int  # position of its tokens in the packed batch
    end: int
    blocks: Tensor  # [blocks]
    mask: Tensor  # [queries_per_kv_head * tokens, context], causal


@dataclass(frozen=True)
class Batch:
    tokens: Tensor  # [tokens], decodes first, then the chunks in order
    positions: Tensor  # [tokens]
    slots: Tensor  # [tokens], where each token's KV entry goes: block * block_size + offset
    sample: Tensor  # [samples], packed positions whose logits are needed
    num_decodes: int
    decodes: DecodeGroup | None
    chunks: list[PromptChunk]


class KVPool:
    """The KV tensors, indexed by physical block."""

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        shape = (num_blocks * block_size, config.num_kv_heads, config.head_dim)
        self.block_size = block_size
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(config.num_layers)]

    def write(self, layer: int, slots: Tensor, k: Tensor, v: Tensor) -> None:
        self.k[layer].index_copy_(0, slots, k)
        self.v[layer].index_copy_(0, slots, v)

    def read(self, layer: int, blocks: Tensor) -> tuple[Tensor, Tensor]:
        """Copy blocks into contiguous [..., kv_heads, context, head_dim] tensors.

        This copy is the price of paging without a custom kernel: the scattered history is
        read, written out contiguously, and read again by attention. A kernel that follows
        the block table directly would read it once.
        """
        return self._gather(self.k[layer], blocks), self._gather(self.v[layer], blocks)

    def _gather(self, pool: Tensor, blocks: Tensor) -> Tensor:
        paged = pool.view(-1, self.block_size, *pool.shape[1:])
        return paged[blocks].flatten(-4, -3).transpose(-3, -2)


def rope(config: ModelConfig, positions: Tensor) -> tuple[Tensor, Tensor]:
    steps = torch.arange(0, config.head_dim, 2, device=positions.device, dtype=torch.float32)
    angles = positions.float()[:, None] / config.rope_theta ** (steps / config.head_dim)
    return angles.cos()[:, None, :], angles.sin()[:, None, :]


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the pairs (x[i], x[i + d/2]) by a position-dependent angle."""
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Qwen2:
    def __init__(self, config: ModelConfig, weights: dict[str, Tensor]) -> None:
        self.config = config
        self.w = weights
        self.embed = weights["model.embed_tokens.weight"]
        self.head = self.embed if config.tie_word_embeddings else weights["lm_head.weight"]

    @property
    def device(self) -> torch.device:
        return self.embed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed.dtype

    @classmethod
    def load(cls, path: str | Path, device: str, dtype: torch.dtype) -> Qwen2:
        from safetensors import safe_open

        config = ModelConfig.from_hf(path)
        weights = {}
        for file in sorted(Path(path).glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                    layer = name.split(".")[2] if name.startswith("model.layers.") else "0"
                    if int(layer) < config.num_layers:
                        weights[name] = f.get_tensor(name).to(device=device, dtype=dtype)
        return cls(config, weights)

    def norm(self, x: Tensor, name: str) -> Tensor:
        # Squares overflow float16 above 255, so the mean is taken in float32.
        wide = x.float()
        scale = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps)
        return (wide * scale).to(x.dtype) * self.w[name]

    @torch.inference_mode()
    def forward(self, batch: Batch, pool: KVPool) -> Tensor:
        """Logits for the sampled positions, [samples, vocab]."""
        x = self.embed[batch.tokens]
        cos, sin = rope(self.config, batch.positions)
        for i in range(self.config.num_layers):
            p = f"model.layers.{i}."
            x = x + self.attention(
                i, self.norm(x, p + "input_layernorm.weight"), cos, sin, batch, pool
            )
            h = self.norm(x, p + "post_attention_layernorm.weight")
            gate = F.silu(F.linear(h, self.w[p + "mlp.gate_proj.weight"]))
            up = F.linear(h, self.w[p + "mlp.up_proj.weight"])
            x = x + F.linear(gate * up, self.w[p + "mlp.down_proj.weight"])
        return F.linear(self.norm(x[batch.sample], "model.norm.weight"), self.head)

    def attention(
        self, layer: int, x: Tensor, cos: Tensor, sin: Tensor, batch: Batch, pool: KVPool
    ) -> Tensor:
        c = self.config
        p = f"model.layers.{layer}.self_attn."
        n = x.shape[0]
        q = F.linear(x, self.w[p + "q_proj.weight"], self.w[p + "q_proj.bias"])
        k = F.linear(x, self.w[p + "k_proj.weight"], self.w[p + "k_proj.bias"])
        v = F.linear(x, self.w[p + "v_proj.weight"], self.w[p + "v_proj.bias"])
        q = rotate(q.view(n, c.num_heads, c.head_dim), cos, sin)
        k = rotate(k.view(n, c.num_kv_heads, c.head_dim), cos, sin)
        # Write first, then read, so every token sees itself and the rest of its chunk.
        pool.write(layer, batch.slots, k, v.view(n, c.num_kv_heads, c.head_dim))

        # Several query heads share one KV head. Rather than copy the KV per query head, the
        # extra heads are laid out as extra queries against the same KV.
        q = q.view(n, c.num_kv_heads, c.queries_per_kv_head, c.head_dim)
        out = []
        if batch.decodes is not None:
            keys, values = pool.read(layer, batch.decodes.blocks)
            y = F.scaled_dot_product_attention(
                q[: batch.num_decodes], keys, values, attn_mask=batch.decodes.mask
            )
            out.append(y.reshape(batch.num_decodes, c.hidden_size))
        for chunk in batch.chunks:
            size = chunk.end - chunk.begin
            keys, values = pool.read(layer, chunk.blocks)
            queries = q[chunk.begin : chunk.end].permute(1, 2, 0, 3).flatten(1, 2)
            y = F.scaled_dot_product_attention(
                queries[None], keys[None], values[None], attn_mask=chunk.mask
            )[0]
            y = y.view(c.num_kv_heads, c.queries_per_kv_head, size, c.head_dim)
            out.append(y.permute(2, 0, 1, 3).reshape(size, c.hidden_size))
        return F.linear(torch.cat(out), self.w[p + "o_proj.weight"])
