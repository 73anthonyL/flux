"""SIMULATED: which mechanism matters, on which workload, before spending GPU hours.

Runs the real scheduler and allocator against the cost model. With the default constants
the numbers are predictions from guessed T4 efficiency, not measurements. Pass a file from
bench/calibrate.py to use fitted constants.

    python bench/ablation_sim.py [--hardware results/t4_hardware.json]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from workloads import TARGET, WORKLOADS, make

from flux.config import QWEN2_5_1_5B as MODEL
from flux.cost_model import T4_GUESS, CostModel, Hardware
from flux.engine import Engine
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.scheduler import Policy, SchedulerConfig

BLOCK = 16
SEEDS = range(3)

SYSTEMS = {
    "static batching": (Policy.STATIC, 2048, False),
    "continuous, prefill first": (Policy.PREFILL_FIRST, 2048, False),
    "continuous, chunked prefill": (Policy.CHUNKED, 512, False),
    "chunked + prefix cache": (Policy.CHUNKED, 512, True),
}


def simulate(job: tuple[str, str, int, Hardware, float]) -> dict:
    system, workload, seed, hardware, kv_gb = job
    policy, step_tokens, prefix_caching = SYSTEMS[system]
    blocks = int(kv_gb * 1e9) // (MODEL.kv_bytes_per_token() * BLOCK)
    engine = Engine(
        SimExecutor(CostModel(MODEL, hardware)),
        KVCache(blocks, BLOCK, prefix_caching),
        SchedulerConfig(max_running=64, max_step_tokens=step_tokens, policy=policy),
    )
    return summarize(engine.run(*make(workload, MODEL.vocab_size, seed)), TARGET)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--kv-gb", type=float, default=8.0)
    parser.add_argument("--out", type=Path, default=Path("results/ablation_sim.json"))
    args = parser.parse_args()
    hardware = Hardware(**json.loads(args.hardware.read_text())["fit"]) if args.hardware else None

    jobs = [
        (s, w, seed, hardware or T4_GUESS, args.kv_gb)
        for w, s, seed in product(WORKLOADS, SYSTEMS, SEEDS)
        if w != "smoke"
    ]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(simulate, jobs))

    rows = []
    print(f"SIMULATED, {'fitted' if hardware else 'GUESSED'} constants, {args.kv_gb} GB of KV\n")
    header = f"{'':30}{'tok/s':>7}{'TTFT p50':>10}{'p95':>8}{'gap p99':>9}"
    print(header + f"{'met target':>12}{'cached':>8}{'preempt':>9}")
    for i in range(0, len(jobs), len(SEEDS)):
        system, workload = jobs[i][:2]
        runs = results[i : i + len(SEEDS)]
        mean = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        if system == next(iter(SYSTEMS)):
            print(f"\n{workload}")
        print(
            f"  {system:28}{mean['output_tokens_per_s']:7.0f}{mean['ttft_p50']:9.2f}s"
            f"{mean['ttft_p95']:7.2f}s{1e3 * mean['gap_p99']:7.0f}ms"
            f"{mean['met_target_fraction']:12.0%}{mean['cached_prompt_fraction']:8.0%}"
            f"{mean['preemptions']:9.0f}"
        )
        rows.append({"system": system, "workload": workload, "mean": mean, "runs": runs})
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(
        json.dumps({"simulated": True, "fitted": bool(hardware), "rows": rows}, indent=1)
    )


if __name__ == "__main__":
    main()
