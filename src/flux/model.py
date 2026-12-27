"""Forward pass of Qwen2.5, Qwen3 and Llama 3 over a mixed batch of decodes and prompt chunks.

Everything except attention treats tokens independently, so all tokens of a step are
packed into one [tokens, hidden] tensor and share one pass over the weights. Only
attention needs to know which request a token belongs to.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from .adapters import InUse
from .config import ModelConfig
from .invariant import Invariant
from .paged_attention import DecodeAttention, gather
from .quantized import FourBit, best_product, quantize


@dataclass(frozen=True)
class DecodeGroup:
    """One token each for several requests, attending to histories of different lengths."""

    blocks: Tensor  # [requests, blocks], int32, short tables padded with block 0
    lengths: Tensor  # [requests], int32, history including the new token


@dataclass(frozen=True)
class PromptChunk:
    """Several consecutive tokens of one request."""

    begin: int  # position of its tokens in the packed batch
    end: int
    blocks: Tensor  # [blocks]
    mask: Tensor  # [tokens, context], causal: added to the scores, so 0 or -inf


@dataclass(frozen=True)
class Batch:
    tokens: Tensor  # [tokens], decodes first, then the chunks in order
    positions: Tensor  # [tokens]
    slots: Tensor  # [tokens], where each token's KV entry goes: block * block_size + offset
    sample: Tensor | None  # [samples], packed positions whose logits are needed, or all
    num_decodes: int
    decodes: DecodeGroup | None
    chunks: list[PromptChunk]
    adapters: InUse | None = None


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
        # One tensor, so that a block can be copied from or to all layers at once.
        self.all = torch.zeros((2 * config.num_layers, *shape), dtype=dtype, device=device)
        self.k = list(self.all[: config.num_layers])
        self.v = list(self.all[config.num_layers :])

    def write(self, layer: int, slots: Tensor, k: Tensor, v: Tensor) -> None:
        self.k[layer].index_copy_(0, slots, k)
        self.v[layer].index_copy_(0, slots, v)


def rope_speeds(config: ModelConfig, device: torch.device) -> Tensor:
    """By which angle each pair of a head is rotated per position."""
    steps = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
    speeds = config.rope_theta ** (-steps / config.head_dim)
    if s := config.rope_scaling:
        # How often a pair turns within the texts that the model was first trained on. Those that
        # turn rarely get slower by `factor`, and in between the change is gradual.
        turns = s.original_max_position_embeddings * speeds / (2 * math.pi)
        fast = (turns - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor)
        speeds = torch.lerp(speeds / s.factor, speeds, fast.clamp(0, 1))
    return speeds.to(device)


def rope(speeds: Tensor, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """What `rotate` multiplies by at each position. The angles need float32."""
    angles = positions.float()[:, None] * speeds
    cos, sin = angles.cos(), angles.sin()
    return (
        torch.cat((cos, cos), dim=-1)[:, None, :].to(dtype),
        torch.cat((-sin, sin), dim=-1)[:, None, :].to(dtype),
    )


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the pairs (a, b) = (x[i], x[i + d/2]) by a position-dependent angle.

    That is (a cos - b sin, b cos + a sin). Rolling by d/2 turns (a, b) into (b, a), and the minus
    sign is already in `sin`, so three operations are enough.
    """
    return torch.addcmul(x * cos, x.roll(x.shape[-1] // 2, dims=-1), sin)


def divided(name: str) -> int | None:
    """The axis along which several GPUs divide a weight, or None if all of them need all of it."""
    if any(part in name for part in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")):
        return 0  # each computes some of the outputs
    if any(part in name for part in ("o_proj", "down_proj")):
        return 1  # each has some of the inputs
    return None


class Model:
    def __init__(
        self, config: ModelConfig, weights: dict[str, Tensor | FourBit], rank: int = 0
    ) -> None:
        self.config = config
        self.rank = rank  # which of `config.gpus` shares this is
        self.product: Callable[..., Tensor] = F.linear
        self.w = weights
        self.embed = weights["model.embed_tokens.weight"]
        self.head = self.embed if config.tie_word_embeddings else weights["lm_head.weight"]
        attention = [f"model.layers.{i}.self_attn." for i in range(config.num_layers)]
        mlp = [f"model.layers.{i}.mlp." for i in range(config.num_layers)]
        self.qkv = [self.stack(p, ("q_proj", "k_proj", "v_proj"), ".weight") for p in attention]
        self.qkv_bias = [
            self.stack(p, ("q_proj", "k_proj", "v_proj"), ".bias") if config.qkv_bias else None
            for p in attention
        ]
        self.qk_scale = [self.query_key_scale(p) if config.qk_norm else None for p in attention]
        self.rope_speeds = rope_speeds(config, self.device)
        self.gate_up = [self.stack(p, ("gate_proj", "up_proj"), ".weight") for p in mlp]
        if any(isinstance(w, FourBit) for w in weights.values()):
            self.four_bit_product = best_product(self.device)

    def stack(self, prefix: str, parts: tuple[str, ...], suffix: str) -> Tensor | FourBit:
        """Weights that multiply the same input, joined so that one product does them all.

        Every launch costs time however little it computes, which matters for small batches. The
        original weights become views of the joined one, so nothing is stored twice.
        """
        names = [prefix + part + suffix for part in parts]
        separate = [self.w[name] for name in names]
        joined = (FourBit if isinstance(separate[0], FourBit) else torch).cat(separate)
        views = joined.split([len(self.w[name]) for name in names])
        self.w.update(zip(names, views, strict=True))
        return joined

    def query_key_scale(self, prefix: str) -> Tensor:
        """The weights of both norms for every head, so that one product applies them all."""
        c = self.config
        q, k = (self.w[f"{prefix}{name}_norm.weight"] for name in "qk")
        return torch.cat((q.expand(c.num_heads, -1), k.expand(c.num_kv_heads, -1)))

    @property
    def device(self) -> torch.device:
        return self.embed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed.dtype

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str,
        dtype: torch.dtype,
        bits: int = 16,
        rank: int = 0,
        gpus: int = 1,
    ) -> Model:
        """With 4 bits the matrices are rounded one by one, so all of them never need to fit. With
        several GPUs this reads the share of one of them."""
        from safetensors import safe_open

        config = ModelConfig.from_hf(path).split(gpus)

        def read(file: safe_open, name: str, end: str = "") -> Tensor:
            """`end` is the part of a 4-bit matrix. A row of its parts is a row of the matrix, and
            equal shares of their columns are equal shares of its columns."""
            tensor = file.get_slice(name + end)
            axis = None if gpus == 1 else divided(name)
            if axis is None:
                return tensor[:]
            size = tensor.get_shape()[axis] // gpus
            mine = slice(rank * size, (rank + 1) * size)
            return tensor[mine] if axis == 0 else tensor[:, mine]

        weights = {}
        for file in sorted(Path(path).glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as f:
                for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                    layer = name.split(".")[2] if name.startswith("model.layers.") else "0"
                    if int(layer) >= config.num_layers or name.endswith(".lines"):
                        continue
                    if name.endswith(".words"):  # from gptq.py
                        name = name.removesuffix(".words")
                        packed = FourBit(*(read(f, name, x) for x in (".words", ".lines")))
                        weights[name] = packed.to(device)
                        continue
                    w = read(f, name).to(device=device, dtype=dtype)
                    weights[name] = quantize(w) if bits == 4 and w.ndim == 2 else w
        return cls(config, weights, rank)

    def norm(self, x: Tensor, name: str) -> Tensor:
        # PyTorch takes the mean of squares in float32 here. In float16, anything above 255
        # would overflow when squared.
        return F.rms_norm(x, (self.config.hidden_size,), self.w[name], self.config.rms_norm_eps)

    def make_invariant(self) -> None:
        """Give each token the same bits in any batch, see invariant.py."""
        if self.config.gpus > 1 or any(isinstance(w, FourBit) for w in self.w.values()):
            raise ValueError("only a model in 16 or 32 bits on one GPU can be batch-invariant")
        self.product = Invariant()

    def linear(self, x: Tensor, weight: Tensor | FourBit, bias: Tensor | None = None) -> Tensor:
        if isinstance(weight, Tensor):
            return self.product(x, weight, bias)
        y = self.four_bit_product(x, weight)
        return y if bias is None else y + bias

    def adapted(
        self,
        name: str,
        layer: int,
        x: Tensor,
        batch: Batch,
        weight: Tensor | FourBit,
        bias: Tensor | None = None,
    ) -> Tensor:
        y = self.linear(x, weight, bias)
        return y if batch.adapters is None else batch.adapters.change(y, x, name, layer)

    def add_up(self, x: Tensor) -> Tensor:
        """The sum over all GPUs. On NVIDIA GPUs this is queued like any other work, so nothing
        waits here."""
        if self.config.gpus > 1:
            dist.all_reduce(x)
        return x

    @torch.inference_mode()
    def forward(
        self, batch: Batch, pool: KVPool, decode_attention: DecodeAttention
    ) -> Tensor | None:
        """Logits for the sampled positions, [samples, vocab]. Only the first GPU computes them."""
        x = self.embed[batch.tokens]
        cos, sin = rope(self.rope_speeds, batch.positions, self.dtype)
        for i in range(self.config.num_layers):
            x = self.layer(i, x, cos, sin, batch, pool, decode_attention)
        if self.rank:
            return None
        x = x if batch.sample is None else x[batch.sample]
        return self.linear(self.norm(x, "model.norm.weight"), self.head)

    def layer(
        self,
        i: int,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        batch: Batch,
        pool: KVPool,
        decode_attention: DecodeAttention,
    ) -> Tensor:
        p = f"model.layers.{i}."
        h = self.norm(x, p + "input_layernorm.weight")
        x = x + self.attention(i, h, cos, sin, batch, pool, decode_attention)
        h = self.norm(x, p + "post_attention_layernorm.weight")
        gate, up = self.adapted("gate_up", i, h, batch, self.gate_up[i]).chunk(2, dim=-1)
        h, down = F.silu(gate) * up, self.w[p + "mlp.down_proj.weight"]
        return x + self.add_up(self.adapted("down", i, h, batch, down))

    def attention(
        self,
        layer: int,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        batch: Batch,
        pool: KVPool,
        decode_attention: DecodeAttention,
    ) -> Tensor:
        c = self.config
        n = x.shape[0]
        heads = self.adapted("qkv", layer, x, batch, self.qkv[layer], self.qkv_bias[layer])
        heads = heads.view(n, -1, c.head_dim)
        qk = heads[:, : -c.num_kv_heads]
        if c.qk_norm:
            qk = F.rms_norm(qk, (c.head_dim,), None, c.rms_norm_eps) * self.qk_scale[layer]
        rotated = rotate(qk, cos, sin)
        q, k = rotated.split([c.num_heads, c.num_kv_heads], dim=1)
        # Write first, then read, so every token sees itself and the rest of its chunk.
        pool.write(layer, batch.slots, k, heads[:, -c.num_kv_heads :])

        # Several query heads share one KV head.
        q = q.view(n, c.num_kv_heads, c.queries_per_kv_head, c.head_dim)
        keys, values = pool.k[layer], pool.v[layer]
        out = []
        if batch.decodes is not None:
            y = decode_attention(
                q[: batch.num_decodes], keys, values, batch.decodes.blocks, batch.decodes.lengths
            )
            out.append(y.reshape(batch.num_decodes, -1))
        for chunk in batch.chunks:
            size = chunk.end - chunk.begin
            # Copying is fine here: hundreds of queries share it, so it is a small part of the
            # work, and PyTorch's attention is well optimized for many queries.
            k_run = gather(keys, chunk.blocks, pool.block_size)
            v_run = gather(values, chunk.blocks, pool.block_size)
            queries, mask = q[chunk.begin : chunk.end], chunk.mask
            if size % 32 == 1:
                # The kernel of PyTorch 2.11 for NVIDIA GPUs works on 32 queries at a time. One that
                # is alone in the last 32 gets the mask of the first and sees almost nothing.
                queries, mask = (torch.cat((x, x[-1:])) for x in (queries, mask))
            # The KV heads are a batch here, so that one mask serves all heads.
            y = F.scaled_dot_product_attention(
                queries.permute(1, 2, 0, 3),
                k_run[:, None].expand(-1, c.queries_per_kv_head, -1, -1),
                v_run[:, None].expand(-1, c.queries_per_kv_head, -1, -1),
                attn_mask=mask,
            )
            out.append(y[:, :, :size].permute(2, 0, 1, 3).reshape(size, -1))
        y = torch.cat(out) if len(out) > 1 else out[0]
        o_proj = self.w[f"model.layers.{layer}.self_attn.o_proj.weight"]
        return self.add_up(self.adapted("o", layer, y, batch, o_proj))
