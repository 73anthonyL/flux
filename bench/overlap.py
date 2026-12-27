"""Does launching a step before the last one has finished help? Both ways take turns.

Every request decodes from the first step to the last, so the batch size stays the same.

    python bench/overlap.py --model DIR --device cuda --out results/t4_overlap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import environment, load

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.scheduler import Request, SchedulerConfig

BLOCK = 16
SHAPES = [(1, 256), (4, 256), (16, 256), (64, 256), (16, 1024)]  # requests, prompt tokens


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
    executor = TorchExecutor(model, blocks, BLOCK)

    def run(count: int, length: int, overlap: bool) -> tuple[np.ndarray, list[list[int]]]:
        """Seconds between decode steps, and the outputs."""
        rng = np.random.default_rng(0)
        prompts = rng.integers(0, model.config.vocab_size, (count, length)).tolist()
        engine = Engine(
            executor,
            KVCache(blocks, BLOCK, prefix_caching=False),
            SchedulerConfig(overlap=overlap, max_step_tokens=2048, admission_reserve=0),
        )
        done = engine.run([Request(i, p, args.new_tokens) for i, p in enumerate(prompts)])
        started = max(r.token_times[0] for r in done.requests)
        ended = min(r.finished_at for r in done.requests)
        times = sorted({t for r in done.requests for t in r.token_times if started < t <= ended})
        outputs = [r.output for r in sorted(done.requests, key=lambda r: r.id)]
        return np.diff(times)[2:], outputs

    rows = []
    print(f"{'':12}{'in turn':>10}{'overlap':>10}   ms between steps, medians")
    for count, length in SHAPES:
        gaps: dict[bool, list[float]] = {False: [], True: []}
        faster = 0
        for r in range(args.rounds + 1):
            measured = {o: run(count, length, o) for o in ((False, True), (True, False))[r % 2]}
            if measured[False][1] != measured[True][1]:
                raise RuntimeError("overlapping changed the output")
            if r > 0:  # the first round is a warm-up
                for overlap, (times, _) in measured.items():
                    gaps[overlap].append(float(np.median(times)))
                faster += gaps[True][-1] < gaps[False][-1]
        plain, overlapped = (float(np.median(gaps[o])) for o in (False, True))
        rows.append({"requests": count, "prompt": length, "in_turn_s": gaps[False],
                     "overlap_s": gaps[True]})  # fmt: skip
        print(
            f"{f'{count} x {length}':12}{1e3 * plain:10.2f}{1e3 * overlapped:10.2f}"
            f"   {plain / overlapped:.2f}x, faster in {faster} of {args.rounds} rounds"
        )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"environment": environment(args.device), "rows": rows}))


if __name__ == "__main__":
    main()
