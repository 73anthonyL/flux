"""The fused kernels of passes.cu against PyTorch's separate operations, on an NVIDIA GPU.

    python bench/passes.py --model DIR --out results/t4_passes.json

First whether they compute the same: all 65,536 inputs that the activation can have, and the output
of whole steps, bit for bit. Then how long they take, alone and as a part of a step. The versions
take turns, so that a change of the clock hits all of them.
"""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from calibrate import plan_for
from common import compare, environment, load

from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.nvcc import build
from flux.passes import CUDA_GROUPS, Fused, Separate

BLOCK = 16
ROWS = (1, 8, 64, 512)
SHAPES = [  # requests that write, their history, tokens of a prompt, its history with these
    (1, 256, 0, 0),
    (4, 1024, 0, 0),
    (8, 1024, 0, 0),
    (16, 1024, 0, 0),
    (64, 256, 0, 0),
    (64, 1024, 0, 0),
    (4, 512, 60, 512),
    (4, 512, 252, 512),
    (0, 0, 512, 1024),
    (8, 1024, 504, 1024),
    (64, 1024, 448, 1024),
]


def fast_math() -> Fused:
    passes = Fused()
    passes.library = build("passes", [f"-DGROUPS={CUDA_GROUPS}"], fast_math=True)
    return passes


def different_gates(passes: Fused) -> dict:
    """How many of all possible gates give another result than PyTorch, with 1 and with others."""
    gates = torch.arange(-(2**15), 2**15, dtype=torch.int32).short().view(torch.half).cuda()
    result = {}
    for name, up in {"1": torch.ones(2**16), "random": torch.randn(2**16)}.items():
        both = torch.cat((gates.view(64, -1), up.half().cuda().view(64, -1)), dim=1)
        ours, theirs = passes.gated(both), Separate().gated(both)
        same = (ours == theirs) | (ours.isnan() & theirs.isnan())
        result[name] = int((~same).sum())
    return result


def alone(model: Model, versions: dict[str, Fused | Separate]) -> list[dict]:
    c, rows = model.config, []
    heads = c.num_heads + 2 * c.num_kv_heads
    pool = [torch.zeros((4096, c.num_kv_heads, c.head_dim)).half().cuda() for _ in "kv"]
    for n in ROWS:
        both = torch.randn((n, 2 * c.intermediate_size), device="cuda").half()
        x = torch.randn((n, heads, c.head_dim), device="cuda").half()
        cos, sin = torch.randn((2, n, 1, c.head_dim), device="cuda").half()
        qk, v, slots = x[:, : -c.num_kv_heads], x[:, -c.num_kv_heads :], torch.randperm(4096)[:n]
        given = {"gated": (both,), "rotate_and_store": (qk, v, cos, sin, slots.cuda(), *pool)}
        for work, tensors in given.items():
            # The attention kernel needs the queries in one piece, so they may have to be copied.
            calls = [
                lambda f=f, tensors=tensors: f(*tensors).contiguous()
                for f in (getattr(p, work) for p in versions.values())
            ]
            times = [1e6 * t for t in compare(calls, "cuda", calls=50)]
            rows.append({"work": work, "tokens": n, "us": dict(zip(versions, times, strict=True))})
            print(f"{work:17} {n:4}", "  ".join(f"{k} {t:.1f}" for k, t in rows[-1]["us"].items()))
    return rows


def variant(model: Model, kind: type[Model] = Model, **changed) -> Model:
    """The same weights in a model with other parts."""
    other = object.__new__(kind)
    other.__dict__.update(model.__dict__, **changed)
    return other


def add_in_the_product(model: Model) -> Model:
    """The same weights in a model whose last products of a block add to `x` themselves. That is one
    pass less, but it rounds once less as well, so the bits change."""

    def adapted(self, name, layer, x, batch, weight, bias=None):
        if name in ("o", "down"):
            return self.onto.addmm_(x, weight.T)
        return self.linear(x, weight, bias)

    def layer(self, i, x, cos, sin, batch, pool, decode_attention):
        p = f"model.layers.{i}."
        self.onto = x
        h = self.norm(x, p + "input_layernorm.weight")
        self.attention(i, h, cos, sin, batch, pool, decode_attention)
        h = self.norm(x, p + "post_attention_layernorm.weight")
        h = self.passes.gated(self.adapted("gate_up", i, h, batch, self.gate_up[i]))
        return self.adapted("down", i, h, batch, self.w[p + "mlp.down_proj.weight"])

    other = variant(model)
    other.adapted = types.MethodType(adapted, other)
    other.layer = types.MethodType(layer, other)
    return other


def whole_steps(
    model: Model, versions: dict[str, Model], rounds: int, reference: str = "separate"
) -> list[dict]:
    num_blocks = 1 + max(d * dc + c for d, dc, _, c in SHAPES) // BLOCK + 64
    executor = TorchExecutor(model, num_blocks, BLOCK)
    pool = executor.pool.all
    pool.normal_()
    rows = []
    for shape in SHAPES:
        cache = KVCache(num_blocks, BLOCK, prefix_caching=False)
        plan = plan_for(cache, *shape)

        def step(name: str, plan: list = plan, cache: KVCache = cache) -> None:
            executor.model = executor.worker.model = versions[name]
            executor.run(plan, cache)
            torch.cuda.synchronize()  # a step without a new token does not wait for the GPU

        results, slots = {}, executor.build(plan, cache).slots
        before = pool[:, slots]
        for name, version in versions.items():
            pool[:, slots] = before
            batch = executor.build(plan, cache)
            logits = version.forward(batch, executor.pool, executor.decode_attention)
            results[name] = logits, pool[:, slots]
        expected = results[reference]
        same = {n: all(map(torch.equal, r, expected)) for n, r in results.items()}
        most = {n: float((r[0] - expected[0]).abs().max()) for n, r in results.items()}
        calls = [lambda n=n: step(n) for n in versions]
        times = [1e3 * t for t in compare(calls, "cuda", calls=4, rounds=rounds)]
        row = dict(zip(("decodes", "history", "tokens", "context"), shape, strict=True))
        rows.append(row | {"ms": dict(zip(versions, times, strict=True))})
        rows[-1] |= {"same_bits": same, "largest_difference_of_logits": most}
        print(shape, "  ".join(f"{n} {t:.2f}" for n, t in rows[-1]["ms"].items()), same, flush=True)
    return rows


def products(model: Model, rounds: int) -> list[dict]:
    """How fast the weights are read, if few tokens are multiplied with them."""
    weights = [*model.qkv, *model.gate_up, model.head]
    weights += [
        model.w[f"model.layers.{i}.{name}.weight"]
        for i in range(model.config.num_layers)
        for name in ("self_attn.o_proj", "mlp.down_proj")
    ]
    size, rows = sum(w.numel() * w.element_size() for w in weights), []
    for n in (1, 2, 4, 8, 16, 32, 64):
        inputs = {w.shape[1]: torch.randn((n, w.shape[1]), device="cuda").half() for w in weights}

        def multiply(inputs: dict = inputs) -> None:
            for w in weights:
                F.linear(inputs[w.shape[1]], w)

        (seconds,) = compare([multiply], "cuda", calls=4, rounds=rounds)
        rows.append({"tokens": n, "ms": 1e3 * seconds, "bytes": size})
        print(
            f"all products for {n} tokens: {1e3 * seconds:.2f} ms, {size / seconds / 1e9:.0f} GB/s"
        )
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.model, "cuda", torch.float16)
    fused, fast = Fused(), fast_math()
    result = {"different_gates": {"exact": different_gates(fused), "fast": different_gates(fast)}}
    print("gates of 65536 that differ:", result["different_gates"])
    versions = {"separate": Separate()}
    versions |= {f"rounds {n}": Fused(rounds=n) for n in (1, 2, 4, 8)}
    versions |= {"groups 8": Fused(groups=8), "fast": fast}
    result["alone"] = alone(model, versions)

    models = {"separate": Separate(), "fused": fused, "fused fast": fast}
    models = {name: variant(model, passes=passes) for name, passes in models.items()}
    models["fused, adding"] = add_in_the_product(models["fused"])
    result["steps"] = whole_steps(model, models, args.rounds)
    result["products"] = products(model, args.rounds)
    gain = [r["ms"]["separate"] / r["ms"]["fused"] for r in result["steps"]]
    print(
        f"whole steps are {min(gain):.2f} to {max(gain):.2f} times as fast, {np.median(gain):.2f}"
    )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result | {"environment": environment("cuda")}, indent=1))


if __name__ == "__main__":
    main()
