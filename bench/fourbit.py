"""What 4-bit weights do for speed.

    python bench/fourbit.py --models DIR ROUNDED_DIR --device cuda --out results/t4_fourbit.json

First single products, with a matrix as large as one of Qwen2.5-1.5B's. The 4-bit kernels read less
than float16 but compute more, and they do so for every token of the batch. So there is a number of
tokens from which it is faster to restore the matrix and use the ordinary product. That number is
measured here and then used.

Then decode steps with each model. All requests decode from the first step to the last. ROUNDED_DIR
is what `python -m flux.gptq` saved.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import environment

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.quantized import CudaProduct, FourBit, TiledProduct, best_product, quantize
from flux.scheduler import Request, SchedulerConfig

BLOCK = 16
SHAPE = (17_920, 1_536)  # gate_proj and up_proj, joined
TOKENS = (1, 2, 4, 8, 12, 16, 24, 32, 64)
CUDA_SHAPES = [(2, 4), (4, 2), (4, 4), (4, 8), (8, 2), (8, 4)]  # warps in a block, rows per warp
EVERYTHING = 10**9


def wait(device: str) -> None:
    {"cuda": torch.cuda, "mps": torch.mps, "cpu": torch.cpu}[device].synchronize()


def milliseconds(work: Callable[[], object], device: str, repeats: int = 20) -> float:
    """The median of five rounds."""
    times = []
    for _ in range(6):
        wait(device)
        began = time.perf_counter()
        for _ in range(repeats):
            work()
        wait(device)
        times.append((time.perf_counter() - began) / repeats * 1e3)
    return float(np.median(times[1:]))


def crossover(product: TiledProduct, device: str) -> tuple[list[dict], int]:
    weight = torch.randn(SHAPE, device=device).half() * 0.02
    packed, rows, few = quantize(weight), [], 0
    for tokens in TOKENS:
        x = torch.randn(tokens, SHAPE[1], device=device).half()
        row = {"tokens": tokens, "float16": milliseconds(lambda x=x: F.linear(x, weight), device)}
        for name, limit in (("four_bit", EVERYTHING), ("restored", 0)):
            product.few = limit
            row[name] = milliseconds(lambda x=x: product(x, packed), device)
        if row["four_bit"] < row["restored"]:
            few = tokens
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
    return rows, few


def shapes(device: str) -> list[dict]:
    """Which division of the work suits this GPU."""
    rows = []
    for size in (SHAPE, (1_536, 8_960)):
        packed = quantize(torch.randn(size, device=device).half() * 0.02)
        for groups, each in CUDA_SHAPES:
            product = CudaProduct(few=EVERYTHING, groups=groups, rows=each)
            for tokens in (1, 8):
                x = torch.randn(tokens, size[1], device=device).half()
                took = milliseconds(lambda p=product, x=x, w=packed: p(x, w), device)
                rows.append({"matrix": size, "tokens": tokens, "groups": groups, "rows": each})
                rows[-1]["milliseconds"] = took
                print(rows[-1], flush=True)
    return rows


def blocks_for(counts: list[int], tokens: int) -> int:
    return max(counts) * -(-tokens // BLOCK)


def decode(executor: TorchExecutor, counts: list[int], prompt: int, new_tokens: int, rounds: int):
    blocks, vocabulary = blocks_for(counts, prompt + new_tokens), executor.model.config.vocab_size
    for count in counts:
        speeds = []
        for i in range(rounds + 1):  # the first round is a warm-up
            rng = np.random.default_rng(i)
            texts = rng.integers(0, vocabulary, (count, prompt)).tolist()
            engine = Engine(
                executor,
                KVCache(blocks, BLOCK, prefix_caching=False),
                SchedulerConfig(max_step_tokens=2048, admission_reserve=0),
            )
            run = engine.run([Request(j, text, new_tokens) for j, text in enumerate(texts)])
            steps = [s.duration for s in run.steps if s.shape.decodes == count]
            speeds.append(float(np.median(steps)))
        yield {"requests": count, "seconds": speeds[1:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result: dict = {"environment": environment(args.device), "prompt": args.prompt}
    result["products"], few = crossover(best_product(torch.device(args.device)), args.device)
    result["few"] = few
    print(f"with more than {few} tokens it is faster to restore a matrix")
    if args.device == "cuda":
        result["shapes"] = shapes(args.device)
    result["models"] = []
    for path in args.models:
        model = Qwen2.load(path, args.device, torch.float16)
        if packed := isinstance(model.head, FourBit):
            model.four_bit_product.few = few
        size = sum(w.bytes if isinstance(w, FourBit) else w.nbytes for w in model.w.values())
        row = {"model": path.name, "bits": 4 if packed else 16, "weights_gb": size / 1e9}
        row["steps"] = []
        result["models"].append(row)
        blocks = blocks_for(args.counts, args.prompt + args.new_tokens)
        executor = TorchExecutor(model, blocks, BLOCK)
        for step in decode(executor, args.counts, args.prompt, args.new_tokens, args.rounds):
            row["steps"].append(step)
            seconds = np.median(step["seconds"])
            print(
                f"{row['bits']} bits, {size / 1e9:.2f} GB, {step['requests']:3} requests: "
                f"{seconds * 1e3:6.1f} ms per step, {step['requests'] / seconds:6.1f} tokens/s",
                flush=True,
            )
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        del model
        gc.collect()
        {"cuda": torch.cuda, "mps": torch.mps}[args.device].empty_cache()


if __name__ == "__main__":
    main()
