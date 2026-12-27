"""How many requests per second can be served before too many of them are slow?

A request is served well if its first token takes at most 2 s and the 99th percentile of its gaps
between tokens is at most 0.2 s (`TARGET` in workloads.py). Capacity is the highest rate at which
90% of requests are served well. The requests are recorded traffic, replayed faster or slower.

`predict` needs no GPU. It lets the real scheduler run on a virtual clock whose step times come
from the few dozen single steps that calibrate.py measured. `compare` puts recorded runs of
serve.py next to that. The answer depends a little on the rates tried, so use the same for both.

    python bench/capacity.py predict --hardware results/t4_run2/hardware.json --out prediction.json
    python bench/capacity.py compare --prediction prediction.json --runs results/t4_*_at_*.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from common import SMALL
from workloads import TARGET, TRACE_REQUESTS, TRACES, make

from flux.config import QWEN2_5_1_5B
from flux.cost_model import CostModel, LinearModel, StepShape, fit
from flux.engine import Engine
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.scheduler import SchedulerConfig

BLOCK = 16
ENOUGH = 0.9
RATES = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
SHOWN = ("met_target_fraction", "ttft_p50", "ttft_p95", "gap_p50", "gap_p99")


def capacity(rates: Sequence[float], met: Sequence[float]) -> float | None:
    """The rate at which the fraction served well first drops to ENOUGH, on a straight line between
    the two rates around it. None if the rates tried do not contain it."""
    for i, fraction in enumerate(met):
        if fraction < ENOUGH:
            if i == 0:
                return None
            share = (met[i - 1] - ENOUGH) / (met[i - 1] - fraction)
            return rates[i - 1] + share * (rates[i] - rates[i - 1])
    return None


def step_models(path: Path) -> dict[str, CostModel | LinearModel]:
    """The two rival models of step time, fitted to the steps of one calibration that were not held
    out. The rates of matrix products and memory were measured there on their own."""
    recorded = json.loads(path.read_text())
    config = SMALL if recorded["model"] == "random-small" else QWEN2_5_1_5B
    fields = StepShape.__dataclass_fields__
    fitted = [s for s in recorded["steps"] if not s["held_out"]]
    shapes = [
        StepShape(
            **{k: s[k] for k in fields if k in s} | {"chunks": tuple(map(tuple, s["chunks"]))}
        )
        for s in fitted
    ]
    measured, in_place = [s["measured"] for s in fitted], recorded["in_place"]
    rates = recorded["fit"]["compute"], recorded["fit"]["memory"]
    hardware = fit(config, *rates, shapes, measured, in_place)
    return {
        "roofline": CostModel(config, hardware, in_place),
        "linear": LinearModel(shapes, measured),
    }


def simulate(job: tuple) -> dict:
    model, trace, rate, seed, count, kv_gb, kv_bytes, options = job
    cache = KVCache(int(kv_gb * 1e9) // (kv_bytes * BLOCK), BLOCK)
    engine = Engine(SimExecutor(model), cache, SchedulerConfig(**options))
    return summarize(engine.run(*make(trace, 32_000, seed, rate, count)), TARGET)


def show(title: str, rates: Sequence[float], runs: Sequence[dict]) -> float | None:
    found = capacity(rates, [r["met_target_fraction"] for r in runs])
    print(f"\n{title}: " + (f"{found:.2f} per second" if found else "not between these rates"))
    print(f"{'rate':>8}" + "".join(f"{k.removesuffix('_fraction'):>12}" for k in SHOWN))
    for rate, run in zip(rates, runs, strict=True):
        print(f"{rate:8g}" + "".join(f"{run[k]:12.3g}" for k in SHOWN))
    return found


def predict(args: argparse.Namespace) -> None:
    models = step_models(args.hardware)
    config = next(m.config for m in models.values() if isinstance(m, CostModel))
    cases = list(product(models, args.seeds))
    options = {"first_token_target": args.first_token_target, "max_running": args.max_running}
    jobs = [
        (
            models[name],
            args.trace,
            rate,
            seed,
            args.requests,
            args.kv_gb,
            config.kv_bytes_per_token(),
            options,
        )
        for name, seed in cases
        for rate in args.rates
    ]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(simulate, jobs))
    predictions = []
    for i, (name, seed) in enumerate(cases):
        runs = results[i * len(args.rates) : (i + 1) * len(args.rates)]
        found = show(f"SIMULATED, {name} step times, window {seed}", args.rates, runs)
        predictions.append({"model": name, "seed": seed, "capacity": found, "runs": runs})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "simulated": True,
                "hardware": str(args.hardware),
                "trace": args.trace,
                "rates": args.rates,
                "requests": args.requests,
                "kv_gb": args.kv_gb,
                **options,
                "predictions": predictions,
            },
            indent=1,
        )
    )


def compare(args: argparse.Namespace) -> None:
    predicted = json.loads(args.prediction.read_text())
    groups: dict[str, list[dict]] = {}
    for path in args.runs:
        run = json.loads(path.read_text())
        same = (run["workload"], run["count"]) == (predicted["trace"], predicted["requests"])
        if same and run["rate"]:
            groups.setdefault(path.stem.split("_at_")[0], []).append(run)
    for name, runs in sorted(groups.items()):
        engine, seed = runs[0]["engine"], runs[0]["seed"]
        runs.sort(key=lambda r: r["rate"])
        rates = [r["rate"] for r in runs]
        measured = show(f"MEASURED, {name}, window {seed}", rates, [r["summary"] for r in runs])
        for p in predicted["predictions"] if engine == "flux" and measured else []:
            order = runs[0]["settings"].get("first_token_target")
            if p["seed"] == seed and p["capacity"] and order == predicted.get("first_token_target"):
                error = p["capacity"] / measured - 1
                print(
                    f"  predicted with {p['model']} step times: {p['capacity']:.2f} ({error:+.0%})"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    first = commands.add_parser("predict")
    first.set_defaults(run=predict)
    first.add_argument("--hardware", type=Path, required=True, help="written by calibrate.py")
    first.add_argument("--trace", choices=TRACES, default="azure-chat")
    first.add_argument("--rates", type=float, nargs="+", default=RATES)
    first.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    first.add_argument("--requests", type=int, default=TRACE_REQUESTS)
    first.add_argument("--kv-gb", type=float, default=8.0)
    first.add_argument(
        "--max-running", type=int, default=SchedulerConfig.max_running, help="requests at once"
    )
    first.add_argument("--first-token-target", type=float, help="see SchedulerConfig")
    first.add_argument("--out", type=Path, required=True)
    second = commands.add_parser("compare")
    second.set_defaults(run=compare)
    second.add_argument("--prediction", type=Path, required=True)
    second.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
