"""Does guessing ahead help on real text? The same requests with and without it.

Three kinds of request, from most to least repetition of the prompt in the answer:

    edit    return a function from Python's standard library with a small change
    quote   copy the sentences of a documentation page that answer a question
    chat    questions without any source text, where there is little to find

Answers are greedy and end where the model ends them. Runs of all settings take turns. A step with
guesses has more rows, and float16 products of another size round differently, so a near tie can
turn out the other way. Every answer that changes is therefore judged again in float32.

    python bench/speculate.py --model DIR --device cuda --out results/t4_speculation.json
"""

from __future__ import annotations

import argparse
import colorsys
import fnmatch
import heapq
import inspect
import json
import shlex
import statistics
import textwrap
from pathlib import Path

import numpy as np
import torch
from common import environment
from compare_hf import explain_splits
from tokenizers import Tokenizer

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.scheduler import Request, SchedulerConfig
from flux.server import Text

BLOCK = 16
FUNCTIONS = [
    (textwrap.indent, "Rename the parameter `prefix` to `margin`."),
    (heapq._siftup, "Rename the variable `pos` to `index`."),
    (heapq.nsmallest, "Remove every comment."),
    (colorsys.rgb_to_hls, "Add type hints to the parameters."),
    (statistics.linear_regression, "Remove the docstring."),
    (textwrap.dedent, "Rename the variable `margin` to `indent`."),
    (shlex.join, "Rename the function to `quote_all`."),
    (fnmatch.filter, "Rename the variable `result` to `matches`."),
]
PAGES = [
    (heapq.merge, "what the function returns"),
    (textwrap.TextWrapper, "how long lines are handled"),
    (statistics.quantiles, "what the parameter n means"),
    (statistics.correlation, "what the result means"),
    (json.dumps, "what the indent parameter does"),
    (json.JSONDecoder, "how types are translated"),
    (statistics.linear_regression, "what the parameters mean"),
    (argparse.ArgumentParser, "what the arguments are"),
]
QUESTIONS = [
    "Why is the sky blue at noon and red at sunset?",
    "Give me three tips for a first job interview.",
    "Explain what a hash table is to a ten-year-old.",
    "Write a short story about a lighthouse keeper who finds a letter.",
    "What are the trade-offs between renting and buying a home?",
    "How does a vaccine teach the immune system?",
    "Suggest a simple dinner with rice, eggs and spinach.",
    "What caused the fall of the Western Roman Empire?",
]


def prompts() -> dict[str, list[str]]:
    edit = "Here is a Python function. {} Reply with the complete new function only.\n\n{}"
    quote = "Copy, word for word, the sentences of this text that say {}.\n\n{}"
    return {
        "edit": [edit.format(change, inspect.getsource(f)) for f, change in FUNCTIONS],
        "quote": [quote.format(topic, inspect.getdoc(page)[:3000]) for page, topic in PAGES],
        "chat": QUESTIONS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--draft-tokens", type=int, nargs="+", default=[0, 4, 8, 16])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.draft_tokens[0] != 0:
        raise SystemExit("the first setting is the baseline and must be 0")
    text = Text(Tokenizer.from_file(str(args.model / "tokenizer.json")))
    model = Qwen2.load(args.model, args.device, torch.float16)
    blocks = 32_768 // BLOCK
    executor = TorchExecutor(model, blocks, BLOCK)

    def run(texts: list[str], concurrency: int, draft_tokens: int) -> tuple[float, list[Request]]:
        config = SchedulerConfig(max_running=concurrency, draft_tokens=draft_tokens)
        requests = [
            Request(i, text.chat_prompt([{"role": "user", "content": t}]), args.new_tokens,
                    stop_tokens=text.stop_tokens)
            for i, t in enumerate(texts)
        ]  # fmt: skip
        executor.restart_clock()
        done = Engine(executor, KVCache(blocks, BLOCK), config).run(requests).requests
        return max(r.finished_at for r in done), sorted(done, key=lambda r: r.id)

    rows, answers, changed = [], {}, {}
    print(f"{'':8}{'at once':>8}{'guesses':>8}{'tok/s':>8}{'speedup':>9}{'right':>8}{'same':>7}")
    for kind, texts in prompts().items():
        for concurrency in args.concurrency:
            run(texts[:2], concurrency, args.draft_tokens[-1])  # warm-up
            speeds: dict[int, list[float]] = {n: [] for n in args.draft_tokens}
            last = {}
            for r in range(args.rounds):
                order = args.draft_tokens[r % len(speeds) :] + args.draft_tokens[: r % len(speeds)]
                for n in order:
                    seconds, last[n] = run(texts, concurrency, n)
                    speeds[n].append(sum(len(q.output) for q in last[n]) / seconds)
            plain = [q.output for q in last[0]]
            answers[kind] = ["".join(text.pieces(output)) for output in plain]
            for n in args.draft_tokens:
                for q, p in zip(last[n], plain, strict=True):
                    if q.output != p:
                        changed[kind, q.id, tuple(p), tuple(q.output)] = q.prompt
                guessed = sum(q.guessed_tokens for q in last[n])
                row = {
                    "kind": kind,
                    "concurrency": concurrency,
                    "draft_tokens": n,
                    "tokens_per_s": speeds[n],
                    "speedup": float(np.median(speeds[n]) / np.median(speeds[0])),
                    "right_guesses": sum(q.accepted_tokens for q in last[n]) / max(guessed, 1),
                    "identical_answers": sum(
                        q.output == p for q, p in zip(last[n], plain, strict=True)
                    ),
                    "output_tokens": sum(len(q.output) for q in last[n]),
                }
                rows.append(row)
                print(
                    f"{kind:8}{concurrency:8}{n:8}{np.median(speeds[n]):8.0f}"
                    f"{row['speedup']:8.2f}x{row['right_guesses']:8.0%}"
                    f"{row['identical_answers']:4}/{len(texts)}"
                )
    plain, guessing = ([list(key[i]) for key in changed] for i in (2, 3))
    splits = explain_splits(model, list(changed.values()), plain, guessing)
    for key, split in zip(changed, splits, strict=True):
        split["kind"], split["request"] = key[:2]
        print(
            f"{key[0]} {key[1]} splits at token {split['token']}: the choices are "
            f"{abs(split['flux_minus_other_float32']):.4f} apart in float32, typically "
            f"{split['typical_gap_float32']:.4f}; the two likeliest: {split['both_in_top_two']}"
        )
    args.out.parent.mkdir(exist_ok=True)
    result = {
        "environment": environment(args.device),
        "rows": rows,
        "splits": splits,
        "answers": answers,
    }
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
