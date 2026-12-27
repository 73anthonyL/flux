"""Check the cost model against a recorded flux run, separating two kinds of error.

step error      Give the model the exact batches that ran. How wrong are the step times?
schedule drift  Let the simulator schedule for itself. A mistimed step changes which
                requests have arrived by the next one, so batches diverge. How wrong are
                the user-visible numbers now?

python bench/predict.py --run results/run.json --hardware results/t4_hardware.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from common import SMALL
from workloads import TARGET, make

from flux.config import ModelConfig
from flux.cost_model import CostModel, Hardware, StepShape, relative_errors
from flux.engine import Engine
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.scheduler import Policy, SchedulerConfig

COMPARED = ("output_tokens_per_s", "ttft_p50", "ttft_p95", "gap_p50", "gap_p99")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    args = parser.parse_args()
    recorded = json.loads(args.run.read_text())
    hardware = Hardware(**json.loads(args.hardware.read_text())["fit"])
    small = recorded["model"] == "random-small"
    config = SMALL if small else ModelConfig.from_hf(recorded["model"])
    cost = CostModel(
        config, hardware, recorded["settings"]["decode_attention"] != "GatherAttention"
    )

    steps = [
        StepShape(**s["shape"] | {"chunks": tuple(map(tuple, s["shape"]["chunks"]))})
        for s in recorded["steps"]
    ]
    durations = [s["duration"] for s in recorded["steps"]]
    errors = relative_errors(cost, steps, durations)
    predicted = sum(cost.step_time(s) for s in steps)
    print(f"step error over {len(steps)} recorded steps")
    print(f"  per step: median |error| {np.median(np.abs(errors)):.1%}")
    print(f"  total busy time: {predicted / sum(durations) - 1:+.1%}\n")

    settings = recorded["settings"]
    cache = KVCache(settings["blocks"], settings["block_size"], settings["prefix_cache"])
    scheduler = SchedulerConfig(
        max_running=settings["max_running"],
        max_step_tokens=settings["max_step_tokens"],
        policy=Policy(settings["policy"]),
        admission_reserve=settings["admission_reserve"],
    )
    run = Engine(SimExecutor(cost), cache, scheduler).run(
        *make(
            recorded["workload"],
            config.vocab_size,
            recorded["seed"],
            recorded.get("rate"),
            len(recorded["requests"]),
        )
    )
    simulated, measured = summarize(run, TARGET), recorded["summary"]
    print(
        f"free-running simulation, step error plus drift\n{'':24}{'measured':>10}{'simulated':>11}"
    )
    for key in COMPARED:
        ratio = simulated[key] / measured[key] - 1
        print(f"  {key:22}{measured[key]:10.4g}{simulated[key]:11.4g}{ratio:+8.1%}")


if __name__ == "__main__":
    main()
