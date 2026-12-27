"""What other users notice while somebody's schema is compiled.

Python runs one thread at a time, so compiling in the server's process takes turns away from the
thread that launches the model's steps. This serves 16 requests, sends a schema that is slow to
compile when some of their tokens have been written, and reports the longest step.

    python bench/stall.py --device mps --out results/m1_stall.json
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
from common import SMALL, environment, random_model

from flux.compiler import Compiler, compile_now
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.patterns import Unsupported
from flux.scheduler import SchedulerConfig
from flux.server import Serving

BLOCK = 16
# The automaton has to remember the last 16 letters. It is given up on at 32,000 states.
SLOW = {"type": "string", "pattern": "^(a|b)*a(a|b){16}$"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = random_model(SMALL, args.device, dtype)
    blocks = args.requests * -(-(32 + args.new_tokens) // BLOCK)
    executor = TorchExecutor(model, blocks, BLOCK)
    prompts = np.random.default_rng(0).integers(SMALL.vocab_size, size=(args.requests, 32)).tolist()
    process = Compiler()
    ways = {"nothing": None, "in a thread": compile_now, "in a process": process}

    def serve(way: str) -> tuple[list[float], float]:
        engine = Engine(executor, KVCache(blocks, BLOCK), SchedulerConfig())
        steps, step = [], engine.step

        def recorded():
            record, finished = step()
            steps.append(record.duration)
            return record, finished

        engine.step = recorded
        serving = Serving(engine)
        streams = [serving.submit(prompt, args.new_tokens) for prompt in prompts]
        while len(steps) < 20:
            time.sleep(0.001)
        began = time.perf_counter()
        if ways[way]:
            with suppress(Unsupported):  # it is too large, which takes a while to find out
                ways[way]("schema", SLOW)
        compiling = time.perf_counter() - began
        for stream in streams:
            list(stream)
        serving.close()
        return steps[5:], compiling

    rows = {way: {"longest": [], "median": [], "compiling": []} for way in ways}
    serve("in a process")  # warm-up
    for _ in range(args.rounds):
        for way, row in rows.items():
            steps, compiling = serve(way)
            row["longest"].append(max(steps))
            row["median"].append(float(np.median(steps)))
            row["compiling"].append(compiling)
    process.close()
    for way, row in rows.items():
        print(f"{way:14}" + "".join(f"{k} {1e3 * np.median(v):8.1f} ms  " for k, v in row.items()))
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment(args.device), "rows": rows}))


if __name__ == "__main__":
    main()
