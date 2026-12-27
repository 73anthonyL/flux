"""Does it help to keep cached prompts in main memory once the GPU has no room for them?

The requests are the same as in routing.py, which says where they are from, but for a single GPU.

    python bench/main_memory.py simulate --out results/main_memory_simulated.json
    python bench/main_memory.py run --model DIR --out results/t4_main_memory.json

`simulate` predicts with step times fitted on a T4 and a guess for the speed of the PCIe link. `run`
measures that speed and then serves the requests on a real GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capacity import TARGET, capacity, step_models
from routing import BLOCK, TRACES, replay

from flux.config import QWEN2_5_1_5B
from flux.engine import Engine, Run
from flux.executor import Executor, SimExecutor, TorchExecutor
from flux.kv_cache import KVCache, MainMemory
from flux.metrics import summarize
from flux.scheduler import SchedulerConfig

BLOCK_BYTES = BLOCK * QWEN2_5_1_5B.kv_bytes_per_token()
SHOWN = ["met_target_fraction", "ttft_p50", "ttft_p95", "gap_p99", "cached_prompt_fraction"]


def blocks_in(gigabytes: float) -> int:
    return int(gigabytes * 1e9 / BLOCK_BYTES)


def serve(executor: Executor, args: argparse.Namespace, name: str, rate: float, gigabytes: float):
    memory = MainMemory(blocks_in(gigabytes)) if gigabytes else None
    cache = KVCache(blocks_in(args.kv_gb), BLOCK, main_memory=memory)
    # Other tokens in each run, as the GPU still has the entries of the last one. That would not
    # change the answers, but nobody has to think about it.
    seed = round(1000 * rate + gigabytes)
    run: Run = Engine(executor, cache, SchedulerConfig()).run(
        replay(name, args.requests, rate, seed)
    )
    return {
        "trace": name,
        "rate": rate,
        "main_memory_gb": gigabytes,
        "blocks_saved": memory.saved if memory else 0,
        "blocks_loaded": memory.loaded if memory else 0,
        **summarize(run, TARGET),
    }


def show(row: dict) -> None:
    head = f"{row['trace']:13}{row['rate']:<6g}{row['main_memory_gb']:4g} GB"
    print(head + "".join(f"{row[k]:9.2f}" for k in SHOWN), flush=True)


def simulated(job: tuple) -> dict:
    model, args, *case = job
    return serve(SimExecutor(model), args, *case)


def simulate(args: argparse.Namespace) -> dict:
    model = step_models(args.hardware)["roofline"]
    cases = [
        (model, args, name, rate, size)
        for name in args.traces
        for size in args.main_memory_gb
        for rate in args.rates
    ]
    rows = []
    with ProcessPoolExecutor(args.processes) as pool:
        for row in pool.map(simulated, cases):
            rows.append(row)
            show(row)
    found = []
    for name in args.traces:
        for size in args.main_memory_gb:
            met = [
                r["met_target_fraction"]
                for r in rows
                if (r["trace"], r["main_memory_gb"]) == (name, size)
            ]
            found.append({"trace": name, "main_memory_gb": size})
            found[-1]["capacity"] = capacity(args.rates, met)
            print(found[-1])
    return {"simulated": True, "hardware": str(args.hardware), "rows": rows, "capacity": found}


def copy_speed(executor: TorchExecutor, count: int = 64) -> dict[str, float]:
    """Bytes per second for each direction, with as many blocks as a step may need."""
    import torch

    wait = {"cuda": torch.cuda, "mps": torch.mps}[executor.model.device.type].synchronize
    blocks = {i: 2 * i for i in range(count)}
    speeds = {}
    for name, copies in (("to_main_memory", (blocks, {})), ("to_gpu", ({}, blocks))):
        times = []
        for _ in range(12):
            wait()
            began = time.perf_counter()
            executor.slots.copy(*copies)
            wait()
            times.append(time.perf_counter() - began)
        speeds[name] = count * BLOCK_BYTES / float(np.median(times[2:]))
    return speeds


def measure(args: argparse.Namespace) -> dict:
    import torch
    from common import environment

    from flux.model import Qwen2

    model = Qwen2.load(args.model, args.device, torch.float16)
    slots = blocks_in(max(args.main_memory_gb))
    executor = TorchExecutor(model, blocks_in(args.kv_gb), BLOCK, num_slots=slots)
    speeds = copy_speed(executor)
    print({name: f"{speed / 1e9:.1f} GB/s" for name, speed in speeds.items()}, flush=True)
    result = {"environment": environment(args.device), "bytes_per_second": speeds, "rows": []}
    for name in args.traces:
        for rate in args.rates:
            for size in args.main_memory_gb:
                executor.restart_clock()
                result["rows"].append(serve(executor, args, name, rate, size))
                show(result["rows"][-1])
                args.out.write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["simulate", "run"])
    parser.add_argument("--traces", nargs="+", default=[*TRACES], choices=[*TRACES])
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 0.75, 1, 1.25, 1.5])
    parser.add_argument("--kv-gb", type=float, default=8)
    parser.add_argument("--main-memory-gb", type=float, nargs="+", default=[0, 16])
    parser.add_argument("--hardware", type=Path, default=Path("results/t4_run3/hardware.json"))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True)
    result = simulate(args) if args.what == "simulate" else measure(args)
    result |= {"requests": args.requests, "kv_gb": args.kv_gb}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
