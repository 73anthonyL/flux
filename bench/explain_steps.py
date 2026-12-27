"""What makes a decode step slow: how many requests, their total history, or the longest one?

Fits a straight line for each explanation on three recorded workloads and tests it on the fourth.

    python bench/explain_steps.py --runs flux_results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WORKLOADS = ("chat-light", "chat-heavy", "chat-shared-prompt", "agents")
EXPLANATIONS = {
    "count only": (),
    "count, total history": ("decode_entries",),
    "count, longest history": ("decode_context",),
    "all three": ("decode_entries", "decode_context"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    steps = {}
    for name in WORKLOADS:
        recorded = json.loads((args.runs / f"t4_flux_{name}.json").read_text())["steps"]
        steps[name] = [s for s in recorded if not s["shape"]["chunks"]]

    def table(steps: list[dict], columns: tuple[str, ...]) -> np.ndarray:
        return np.array([[1, *(s["shape"][c] for c in ("decodes", *columns))] for s in steps])

    print("median |error| on the workload that was left out of the fit")
    print(f"{'':20}" + "".join(f"{name:>24}" for name in EXPLANATIONS))
    for held_out in WORKLOADS:
        train = [s for name in WORKLOADS if name != held_out for s in steps[name]]
        measured = np.array([s["duration"] for s in steps[held_out]])
        row = f"{held_out:20}"
        for columns in EXPLANATIONS.values():
            seconds = np.array([s["duration"] for s in train])
            line = np.linalg.lstsq(table(train, columns), seconds, rcond=None)[0]
            error = np.abs(table(steps[held_out], columns) @ line / measured - 1)
            row += f"{np.median(error):24.1%}"
        print(row)


if __name__ == "__main__":
    main()
