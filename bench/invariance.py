"""Do answers depend on who else is being served, and what does it cost if they must not?

    python bench/invariance.py --model DIR --device cuda --out results/t4_invariance.json

First, single operations: for which numbers of rows does a row get the same bits? Then stories,
each written alone and in several kinds of company, with ordinary products and with invariant ones
(`flux/invariant.py`). Then the time of decode steps and of reading a long prompt with both.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import environment
from fourbit import blocks_for, decode
from parallel import PROMPT, read_prompt

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.invariant import MOST, least_rows
from flux.kv_cache import KVCache
from flux.model import Model, rope
from flux.passes import rotate
from flux.scheduler import Request, SchedulerConfig

BLOCK = 16
ROWS = [1, 2, 3, 4, 6, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64, 65, 100, 128, 200, 256, 384, 512]
TOKENS = 100
TOPICS = [
    "tides",
    "rust",
    "bread",
    "jazz",
    "volcanoes",
    "chess",
    "glaciers",
    "bees",
    "opera",
    "steam",
    "engines",
    "maps",
    "silk",
    "salt",
    "clocks",
    "bridges",
    "owls",
    "paper",
    "coral",
    "trains",
    "tea",
    "comets",
    "mirrors",
    "kites",
]
COMPANY: dict[str, dict] = {
    "8 at once": {},
    "24 at once": {},
    "8 at once, short steps, guesses": {"max_step_tokens": 70, "draft_tokens": 4},
}


def groups(work: Callable[[slice], torch.Tensor]) -> list[list[int]]:
    """The batch sizes that agree with each other. Each computes the same 512 rows, because a
    different order of adding shows in only one of a thousand results or so."""
    found: list[tuple[torch.Tensor, list[int]]] = []
    for n in ROWS:
        starts = [min(at, MOST - n) for at in range(0, MOST, n)]
        y = torch.empty(0)
        for at in starts:
            part = work(slice(at, at + n))
            y = y if len(y) else torch.empty(MOST, *part.shape[1:]).to(part)
            y[at : at + n] = part
        for other, members in found:
            if y.equal(other):
                members.append(n)
                break
        else:
            found.append((y, [n]))
    return [members for _, members in found]


def operations(model: Model) -> dict[str, list[list[int]]]:
    c, device = model.config, model.device
    random = torch.Generator().manual_seed(0)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=random).to(device, model.dtype)

    layer = "model.layers.0."
    x, wide = sample(MOST, c.hidden_size), sample(MOST, c.intermediate_size)
    heads = sample(MOST, c.num_heads + c.num_kv_heads, c.head_dim)
    cos, sin = rope(model.rope_speeds, torch.arange(MOST, device=device), model.dtype)
    o_proj, down = (
        model.w[layer + part] for part in ("self_attn.o_proj.weight", "mlp.down_proj.weight")
    )
    return {
        "norm": groups(lambda i: model.norm(x[i], "model.norm.weight")),
        "activation": groups(lambda i: F.silu(wide[i]) * wide[i]),
        "rotation": groups(lambda i: rotate(heads[i], cos[i], sin[i])),
        "softmax": groups(lambda i: x[i].float().softmax(-1).cumsum(-1)),
        "product for q, k, v": groups(lambda i: F.linear(x[i], model.qkv[0], model.qkv_bias[0])),
        "product for o": groups(lambda i: F.linear(x[i], o_proj)),
        "product for gate, up": groups(lambda i: F.linear(x[i], model.gate_up[0])),
        "product for down": groups(lambda i: F.linear(wide[i], down)),
        "product for logits": groups(lambda i: F.linear(x[i], model.head)[:, :2048]),
    }


def stories(executor: TorchExecutor, path: Path, temperature: float) -> dict:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    form = "<|im_start|>user\nWrite a short story about {}.<|im_end|>\n<|im_start|>assistant\n"
    prompts = [tokenizer.encode(form.format(topic)).ids for topic in TOPICS]

    def write(group: range, **settings: int) -> dict[int, list[int]]:
        requests = [Request(i, prompts[i], TOKENS, temperature=temperature, seed=i) for i in group]
        run = Engine(executor, KVCache(512, BLOCK), SchedulerConfig(32, **settings)).run(requests)
        return {r.id: r.output for r in run.requests}

    everyone = range(len(TOPICS))
    alone = {i: write(range(i, i + 1))[i] for i in everyone}
    row: dict = {"temperature": temperature, "stories": len(TOPICS)}
    for name, settings in COMPANY.items():
        size = int(name.split()[0])
        both = {}
        for first in range(0, len(TOPICS), size):
            both |= write(range(first, first + size), **settings)
        parted = [
            next(
                (n for n, (a, b) in enumerate(zip(alone[i], both[i], strict=True)) if a != b), None
            )
            for i in everyone
        ]
        row[name] = {"same": parted.count(None), "parted_at": parted}
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.8, 0.0])
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--only-operations", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result: dict = {"environment": environment(args.device), "model": args.model.name}
    model = Model.load(args.model, args.device, torch.float16)
    result["operations"] = operations(model)
    for name, found in result["operations"].items():
        print(f"{name:22}", found, flush=True)
    if args.only_operations:
        args.out.write_text(json.dumps(result, indent=1))
        return
    result["modes"] = []
    for invariant in (False, True):
        if invariant:
            model.make_invariant()
            weights = {
                "q, k, v": (model.qkv[0], model.qkv_bias[0]),
                "gate, up": (model.gate_up[0],),
            }
            for name in ("self_attn.o_proj", "mlp.down_proj"):
                weights[name] = (model.w[f"model.layers.0.{name}.weight"],)
            weights["logits"] = (model.head,)
            result["least_rows"] = {name: least_rows(*w) for name, w in weights.items()}
            print("rows needed:", result["least_rows"], flush=True)
        blocks = max(512, blocks_for(args.counts, 320), PROMPT // BLOCK + 1)
        executor = TorchExecutor(model, blocks, BLOCK)
        row: dict = {"invariant": invariant, "answers": [], "steps": []}
        result["modes"].append(row)
        for temperature in args.temperatures:
            row["answers"].append(stories(executor, args.model, temperature))
            same = {name: row["answers"][-1][name]["same"] for name in COMPANY}
            print("invariant" if invariant else "ordinary", temperature, same, flush=True)
        for step in decode(executor, args.counts, 256, 64, args.rounds):
            row["steps"].append(step)
            print(step["requests"], f"{1e3 * np.median(step['seconds']):.1f} ms", flush=True)
        row["prompt_chunks"] = read_prompt(executor, args.rounds)
        print(PROMPT, f"prompt tokens: {1e3 * sum(row['prompt_chunks']):.0f} ms", flush=True)
        args.out.write_text(json.dumps(result, indent=1))
        del executor


if __name__ == "__main__":
    main()
