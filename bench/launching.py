"""Three ways to keep the GPU busy with small steps, taking turns on the same requests.

    in turn    launch a step, wait for its tokens, plan the next one
    overlap    launch a step before the last one has finished
    recorded   repeat the launches of a step from a CUDA graph, with a single call
    both       repeat them, and before the last step has finished

Every request decodes from the first step to the last, so the batch size stays the same.

    python bench/launching.py --model DIR --device cuda --out results/t4_launching.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from common import environment, load

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.graphs import CudaRecorder
from flux.kv_cache import KVCache
from flux.scheduler import Request, SchedulerConfig

BLOCK = 16
# Requests and prompt tokens. Those with 3 and 10 requests are padded to 4 and 12.
SHAPES = [(1, 256), (3, 256), (4, 256), (10, 600), (16, 256), (16, 1024), (64, 256)]
WAYS = {
    "in turn": (False, False),
    "overlap": (False, True),
    "recorded": (True, False),
    "both": (True, True),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = load(args.model, args.device, torch.float16)
    blocks = max(n * -(-(length + args.new_tokens) // BLOCK) for n, length in SHAPES)
    recorder = CudaRecorder() if model.device.type == "cuda" else lambda work: work
    executors = {
        False: TorchExecutor(model, blocks, BLOCK),
        True: TorchExecutor(model, blocks, BLOCK, record=recorder),
    }

    def run(count: int, length: int, way: str) -> tuple[float, list[list[int]]]:
        """The median seconds between decode steps, and the outputs."""
        rng = np.random.default_rng(0)
        prompts = rng.integers(0, model.config.vocab_size, (count, length)).tolist()
        recorded, overlap = WAYS[way]
        engine = Engine(
            executors[recorded],
            KVCache(blocks, BLOCK, prefix_caching=False),
            SchedulerConfig(overlap=overlap, max_step_tokens=2048, admission_reserve=0),
        )
        done = engine.run([Request(i, p, args.new_tokens) for i, p in enumerate(prompts)])
        started = max(r.token_times[0] for r in done.requests)
        ended = min(r.finished_at for r in done.requests)
        times = sorted({t for r in done.requests for t in r.token_times if started < t <= ended})
        outputs = [r.output for r in sorted(done.requests, key=lambda r: r.id)]
        return float(np.median(np.diff(times)[2:])), outputs

    recording = {}
    if args.device == "cuda":
        torch.cuda.empty_cache()  # what loading left behind would be counted as free again later
        began, before = time.perf_counter(), torch.cuda.memory_reserved()
        executors[True].record_all(most_rows=64)
        recording["graphs"] = len(executors[True].graphs.steps)
        recording["seconds"] = time.perf_counter() - began
        recording["bytes"] = torch.cuda.memory_reserved() - before
    print(recording)
    rows = []
    print(f"{'ms between steps':18}" + "".join(f"{way:>10}" for way in WAYS))
    for count, length in SHAPES:
        gaps: dict[str, list[float]] = {way: [] for way in WAYS}
        for i in range(args.rounds + 1):
            order = [*WAYS][i % 4 :] + [*WAYS][: i % 4]
            measured = {way: run(count, length, way) for way in order}
            if i > 0:  # the first round is a warm-up
                for way, (gap, _) in measured.items():
                    gaps[way].append(gap)
        plain = measured["in turn"][1]
        same = {w: sum(map(list.__eq__, out, plain)) for w, (_, out) in measured.items()}
        rows.append({"requests": count, "prompt": length, "seconds": gaps, "same_outputs": same})
        medians = [np.median(gaps[way]) for way in WAYS]
        print(
            f"{f'{count} x {length}':18}"
            + "".join(f"{1e3 * m:10.2f}" for m in medians)
            + f"   {medians[0] / min(medians[2:]):.2f}x, same outputs {[*same.values()]}"
        )
    args.out.parent.mkdir(exist_ok=True)
    result = {"environment": environment(args.device), "recording": recording, "rows": rows}
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
