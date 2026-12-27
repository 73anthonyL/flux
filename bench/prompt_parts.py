"""Where the time of a step goes that reads a part of a prompt, on an NVIDIA GPU.

    python bench/prompt_parts.py --model DIR --out results/t4_prompt_parts.json

PyTorch's profiler records when each piece of work ran on the GPU, and which operation launched it.
What is left between the pieces is time in which the GPU had nothing to do. Profiling itself slows
the launching down, so the whole step is also timed without it.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from calibrate import plan_for
from common import environment, load
from torch.profiler import ProfilerActivity, profile

from flux.executor import TorchExecutor
from flux.kv_cache import KVCache

BLOCK = 16
SHAPES = [  # requests that write, their history, tokens of the prompt, its history with these
    (8, 1024, 0, 0),
    (0, 0, 512, 512),
    (0, 0, 512, 2048),
    (8, 1024, 512, 512),
    (8, 1024, 512, 1024),
    (8, 1024, 512, 2048),
    (8, 1024, 512, 4096),
    (64, 1024, 448, 1024),
]


def parts_of(events: list[dict]) -> dict:
    """GPU time by the operation that launched it, in ms, and how long the GPU did nothing between
    the first and the last piece of work."""
    work = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not work:
        return {}
    # Operations contain others. The last one to begin before a launch is the innermost.
    names: dict[object, str] = {}
    for event in sorted((e for e in events if e.get("cat") == "cpu_op"), key=lambda e: e["ts"]):
        names[event["args"].get("External id")] = event["name"]
    parts: dict[str, float] = defaultdict(float)
    end, idle = min(e["ts"] for e in work), 0.0
    for event in sorted(work, key=lambda e: e["ts"]):
        name = names.get(event["args"].get("External id")) or event["name"].split("(")[0]
        parts[name] += event["dur"] / 1e3
        idle += max(0.0, event["ts"] - end) / 1e3
        end = max(end, event["ts"] + event["dur"])
    ordered = dict(sorted(parts.items(), key=lambda item: -item[1]))
    return {"parts_ms": ordered, "idle_ms": idle, "pieces": len(work)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = load(args.model, "cuda", torch.float16)
    num_blocks = 1 + max(d * dc + c for d, dc, _, c in SHAPES) // BLOCK + 64
    executor = TorchExecutor(model, num_blocks, BLOCK)
    rows = []
    for decodes, history, tokens, context in SHAPES:
        cache = KVCache(num_blocks, BLOCK, prefix_caching=False)
        plan = plan_for(cache, decodes, history, tokens, context)

        def step(plan: list = plan, cache: KVCache = cache) -> float:
            torch.cuda.synchronize()
            start = time.perf_counter()
            executor.run(plan, cache)
            torch.cuda.synchronize()  # a step without a new token does not wait for the GPU
            return time.perf_counter() - start

        times = [step() for _ in range(args.steps + 2)][2:]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recorded:
            step()
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "trace.json"
            recorded.export_chrome_trace(str(file))
            parts = parts_of(json.loads(file.read_text())["traceEvents"])
        row = {"decodes": decodes, "history": history, "tokens": tokens, "context": context}
        rows.append(row | {"step_ms": 1e3 * float(np.median(times)), **parts})
        most = list(parts.get("parts_ms", {}).items())[:7]
        print(f"{decodes} x {history} and {tokens} of {context}: {rows[-1]['step_ms']:.1f} ms")
        print(f"   idle {parts.get('idle_ms', 0):.1f}, pieces {parts.get('pieces', 0)}, ", end="")
        print(", ".join(f"{name} {ms:.1f}" for name, ms in most), flush=True)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment("cuda"), "steps": rows}, indent=1))


if __name__ == "__main__":
    main()
