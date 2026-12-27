"""Compares runs of lm-eval on the same questions: how good each is, and how alike they answer.

    python bench/compare_lm_eval.py --runs "Hugging Face=out/hf" "flux=out/flux" --out FILE

lm-eval (EleutherAI's evaluation harness) asks a server through its public API, and has a mode that
runs a model in Hugging Face's Transformers. With `--log_samples` it writes down what each of them
said about every possible answer. See docs/accuracy.md for the commands.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from common import environment


def samples(folder: Path) -> dict[str, dict[int, dict]]:
    """By test set and question, from the latest run of each."""
    result = {}
    for file in sorted(folder.rglob("samples_*.jsonl"), key=lambda f: f.stat().st_mtime):
        task = file.name.removeprefix("samples_").rsplit("_", 1)[0]
        rows = map(json.loads, file.read_text().splitlines())
        result[task] = {row["doc_id"]: row for row in rows}
    return result


def scores(row: dict) -> np.ndarray:
    """The logarithm of the probability of each possible answer."""
    return np.array([float(answer[0]) for answer in row["filtered_resps"]])


def compare(run: dict[int, dict], first: dict[int, dict]) -> dict:
    assert run.keys() == first.keys(), "these runs had different questions"
    right = [row["acc"] for row in run.values()]
    pairs = [(scores(row), scores(first[i])) for i, row in run.items()]
    differences = np.concatenate([np.abs(a - b) for a, b in pairs])
    return {
        "questions": len(run),
        "accuracy": float(np.mean(right)),
        "standard_error": math.sqrt(np.var(right) / len(right)),
        "same_answer_as_the_first": float(np.mean([a.argmax() == b.argmax() for a, b in pairs])),
        "median_difference_in_log_probability": float(np.median(differences)),
        "largest_difference_in_log_probability": float(differences.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {name: samples(Path(folder)) for name, folder in (r.split("=") for r in args.runs)}
    first = next(iter(runs.values()))
    rows = [
        {"run": name, "test_set": task} | compare(run[task], first[task])
        for task in first
        for name, run in runs.items()
        if task in run
    ]
    for row in rows:
        print(row)
    result = {"environment": environment(args.device), "model": args.model, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
