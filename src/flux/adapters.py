"""Many fine-tuned versions of one model in the same batch (LoRA, arXiv 2106.09685).

A LoRA adapter changes each matrix W to W + B A, where A turns the input into a few numbers, 16 for
example, and B turns these into a change of the output. So a version of the model takes 1 or 2% of
the memory of a whole one, and requests for all versions can share the product with W.

The product with B A is different for every version. Going through the versions one by one would
launch several small products for each, and giving every token a copy of its own adapter reads far
too much memory. Here the adapters in use lie one after the other in `Bank`, as if they were one
adapter with a large rank. Each token is multiplied by all of them at once, and what belongs to the
others is set to zero in between:

    y = x W + ((x A) * mine) B          A [slots * rank, inputs], B [slots * rank, outputs]

Reading each adapter in use once per step cannot be avoided, and this does it exactly once.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig

PARTS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}
"""The products of a layer, which the model joins if they have the same input."""


def shapes(config: ModelConfig) -> dict[str, tuple[int, tuple[int, ...]]]:
    """The inputs of each product, and the outputs of its parts."""
    c = config
    q, kv = c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
    return {
        "qkv": (c.hidden_size, (q, kv, kv)),
        "o": (q, (c.hidden_size,)),
        "gate_up": (c.hidden_size, (c.intermediate_size,) * 2),
        "down": (c.intermediate_size, (c.hidden_size,)),
    }


class Adapter:
    """One adapter in main memory, in the layout of a slot of the bank."""

    def __init__(self, config: ModelConfig, rank: int, dtype: torch.dtype) -> None:
        self.rank = rank
        self.a, self.b = {}, {}
        for name, (inputs, outputs) in shapes(config).items():
            shape = (config.num_layers, len(outputs) * rank)
            self.a[name] = torch.zeros(*shape, inputs, dtype=dtype)
            self.b[name] = torch.zeros(*shape, sum(outputs), dtype=dtype)

    @classmethod
    def load(cls, path: str | Path, config: ModelConfig, dtype: torch.dtype) -> Adapter:
        """From the files that Hugging Face's PEFT writes."""
        from safetensors.torch import load_file

        path = Path(path)
        raw = json.loads((path / "adapter_config.json").read_text())
        if raw.get("peft_type") != "LORA":
            raise ValueError(f"{path}: only LoRA adapters are supported")
        for name in ("use_dora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias"):
            if raw.get(name):
                raise ValueError(f"{path}: {name} is not supported")
        if raw.get("bias", "none") != "none":
            raise ValueError(f"{path}: an adapter with its own biases is not supported")
        rank = raw["r"]
        scale = raw["lora_alpha"] / (math.sqrt(rank) if raw.get("use_rslora") else rank)
        adapter, sizes = cls(config, rank, dtype), shapes(config)
        places = {
            f"base_model.model.model.layers.{layer}.{module}.lora_{side}.weight": (
                (name, layer, part, side)
            )
            for layer in range(config.num_layers)
            for name, modules in PARTS.items()
            for part, module in enumerate(modules)
            for side in "AB"
        }
        weights = load_file(path / "adapter_model.safetensors")
        for key, w in weights.items():
            other = key.translate(str.maketrans("AB", "BA"))
            if key in places and other not in weights:
                raise ValueError(f"{path}: {key} is only half of a change")
            if key not in places:
                raise ValueError(f"{path}: {key} is not a part of the model that can be adapted")
            name, layer, part, side = places[key]
            inputs, outputs = sizes[name]
            expected = (rank, inputs) if side == "A" else (outputs[part], rank)
            if tuple(w.shape) != expected:
                raise ValueError(f"{path}: {key} has shape {tuple(w.shape)}, expected {expected}")
            rows = slice(part * rank, (part + 1) * rank)
            if side == "A":
                adapter.a[name][layer, rows] = w.to(dtype)
            else:
                begin = sum(outputs[:part])
                columns = slice(begin, begin + outputs[part])
                adapter.b[name][layer, rows, columns] = (w.float().T * scale).to(dtype)
        return adapter

    def pin(self) -> None:
        for side in (self.a, self.b):
            for name, w in side.items():
                if w.device.type == "cpu":  # one that is being trained is on the GPU already
                    side[name] = w.pin_memory()


class Bank:
    """Room on the GPU for the adapters that a step uses. The others wait in main memory."""

    def __init__(self, config: ModelConfig, adapters: dict[str, Adapter], slots: int, like: Tensor):
        self.adapters, self.slots = adapters, min(slots, len(adapters))
        self.rank = max(adapter.rank for adapter in adapters.values())
        self.on_nvidia = like.device.type == "cuda"
        if self.on_nvidia:
            for adapter in adapters.values():
                adapter.pin()
        self.a, self.b, self.width = {}, {}, {}
        for name, (inputs, outputs) in shapes(config).items():
            self.width[name] = width = len(outputs) * self.rank
            shape = (config.num_layers, self.slots * width)
            self.a[name] = like.new_zeros(*shape, inputs)
            self.b[name] = like.new_zeros(*shape, sum(outputs))
        self.places: dict[str, int] = {}  # least recently used first

    def bring(self, names: Iterable[str]) -> dict[str, int]:
        """Make sure that these are on the GPU, and say in which slots. Copies are queued behind the
        steps that are still running, so a slot can be reused at once."""
        wanted = dict.fromkeys(names)
        if len(wanted) > self.slots:
            raise ValueError(f"{len(wanted)} adapters in a step, but only {self.slots} slots")
        for name in wanted:
            if name in self.places:
                self.places[name] = self.places.pop(name)
        for name in [name for name in wanted if name not in self.places]:
            free = set(range(self.slots)) - set(self.places.values())
            # Those that this step needs were just moved to the end, so the first is another one.
            slot = min(free) if free else self.places.pop(next(iter(self.places)))
            self._copy(self.adapters[name], slot)
            self.places[name] = slot
        return {name: self.places[name] for name in wanted}

    def replace(self, adapters: dict[str, Adapter]) -> None:
        """Other adapters from now on. One that changed needs another name, because what is on the
        GPU and in the prefix cache is known by its name."""
        if max(adapter.rank for adapter in adapters.values()) > self.rank:
            raise ValueError(f"there is only room for a rank of {self.rank}")
        if known := [n for n, a in adapters.items() if self.adapters.get(n, a) is not a]:
            raise ValueError(f"{known[0]} is already the name of another adapter")
        self.adapters = adapters
        self.places = {name: slot for name, slot in self.places.items() if name in adapters}

    def _copy(self, adapter: Adapter, slot: int) -> None:
        for bank, side in ((self.a, adapter.a), (self.b, adapter.b)):
            for name, w in side.items():
                width = self.width[name]
                place = bank[name][:, slot * width : (slot + 1) * width]
                if w.shape[1] < width:
                    place.zero_()  # the rest of what a larger adapter left here
                parts = width // self.rank
                here = w.to(place.device, non_blocking=self.on_nvidia)
                here = here.unflatten(1, (parts, adapter.rank))
                place.unflatten(1, (parts, self.rank))[:, :, : adapter.rank] = here

    def in_use(self, slots: Tensor, count: int) -> InUse:
        """For tokens with adapters in these slots, or -1 for none. All slots are below `count`."""
        mine = slots[:, None] == torch.arange(count, device=slots.device)
        mine = mine.to(self.a["o"].dtype)
        masks = {width: mine.repeat_interleave(width, 1) for width in set(self.width.values())}
        return InUse(self, {name: masks[width] for name, width in self.width.items()})


@dataclass(frozen=True)
class InUse:
    """What a step needs of the bank."""

    bank: Bank
    mine: dict[str, Tensor]  # for each product [tokens, slots * width], 1 where it is the token's

    def change(self, y: Tensor, x: Tensor, name: str, layer: int) -> Tensor:
        """`y`, plus what each token's own adapter adds to this product for the input `x`."""
        mine = self.mine[name]
        size = mine.shape[1]
        z = F.linear(x, self.bank.a[name][layer, :size]) * mine
        return torch.addmm(y, z, self.bank.b[name][layer, :size])
