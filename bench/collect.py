"""Reduce a folder of recorded runs to one small file: settings and summaries, no per-step data.

python bench/collect.py --runs flux_results/ --out results/t4_serving.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SHOWN = ("output_tokens_per_s", "ttft_p50", "ttft_p95", "gap_p50", "gap_p99", "met_target_fraction")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--note", default="", help="which version of the code this was")
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.runs.glob("*.json")):
        run = json.loads(path.read_text())
        if isinstance(run, dict) and "summary" in run:
            runs[path.stem] = {k: v for k, v in run.items() if k not in ("steps", "requests")}
    print(f"{'':38}" + "".join(f"{k.removesuffix('_fraction')[:12]:>14}" for k in SHOWN))
    for name, run in runs.items():
        print(f"{name:38}" + "".join(f"{run['summary'][k]:14.4g}" for k in SHOWN))
    args.out.write_text(json.dumps({"note": args.note, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
