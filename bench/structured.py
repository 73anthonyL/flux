"""Output that has to match a JSON schema: how many schemas work, and what it costs.

The schemas are those of JSONSchemaBench (MIT licence, arXiv 2501.10868), collected from GitHub,
Kubernetes and others. flux was developed with its validation split. These are the results for the
test split, which was not looked at before.

    python bench/structured.py coverage --out results/structured_coverage.json
    python bench/structured.py generate --model DIR --device cuda --out results/t4_structured.json

`coverage` compiles every schema. For each supported one it writes random texts that the automaton
allows, which the `jsonschema` package then has to accept.

`generate` asks a model for a value for some of the supported schemas, with greedy decoding:

    free       the schema is only in the prompt
    enforced   tokens that would break the schema are ruled out
    guessing   also, text that the schema makes certain is offered as guesses
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jsonschema
import numpy as np
import torch
from common import environment
from tokenizers import Tokenizer

from flux.constrain import Guide, Rules, Vocabulary, token_bytes
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.grammar import Grammar
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.patterns import Unsupported
from flux.scheduler import Request, SchedulerConfig
from flux.server import Text

URL = (
    "https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/"
    "5bd0f4640badc6f3f02df796421d21cb0ca0b141/{}/{}-00000-of-00001.parquet"
)
SOURCES = [
    "Glaiveai2K", "Github_trivial", "Github_easy", "Github_medium", "Github_hard", "Github_ultra",
    "JsonSchemaStore", "Kubernetes", "Snowplow", "WashingtonPost",
]  # fmt: skip
CACHE = Path.home() / ".cache/flux/jsonschemabench"
BLOCK = 16
PROMPT = "Write one realistic JSON value that matches this JSON schema. Answer with the JSON only."
MODES = {"free": 0, "enforced": 0, "guessing": 8}


def load(split: str) -> list[tuple[str, str]]:
    """The source and the text of each schema."""
    import pyarrow.parquet as parquet

    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in SOURCES:
        path = CACHE / f"{source}_{split}.parquet"
        if not path.exists():
            with urllib.request.urlopen(URL.format(source, split), timeout=60) as reply:
                path.write_bytes(reply.read())
        rows += [(source, r["json_schema"]) for r in parquet.read_table(path).to_pylist()]
    return rows


def validator(schema: object, formats: bool):
    kind = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
    return kind(schema, format_checker=kind.FORMAT_CHECKER if formats else None)


def compile_and_check(row: tuple[str, str]) -> dict:
    source, text = row
    schema = json.loads(text)
    began = time.perf_counter()
    try:
        grammar = Grammar(schema)
    except Unsupported as error:
        reason = re.sub(r"(format|pattern|minimum|maximum|\$ref to) .*", r"\1", str(error))
        return {"source": source, "refused": reason}
    except Exception as error:  # a bug in flux
        return {"source": source, "refused": f"crashed: {type(error).__name__}"}
    result = {
        "source": source,
        "seconds": time.perf_counter() - began,
        "states": len(grammar.table),
        "checked": 0,
        "wrong": 0,
    }
    check, rng = validator(schema, formats=True), random.Random(text)
    for wander in (0, 100, 1000):
        written = grammar.random_text(rng, wander)
        try:
            valid = check.is_valid(json.loads(written))
        except ValueError:
            valid = False
        except Exception:  # the schema itself is broken, so there is nothing to compare with
            continue
        result["checked"] += 1
        result["wrong"] += not valid
    return result


def coverage(args: argparse.Namespace) -> dict:
    rows = load(args.split)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(compile_and_check, rows, chunksize=8))
    supported = [r for r in results if "refused" not in r]
    total, works = (Counter(r["source"] for r in rs) for rs in (results, supported))
    for source in SOURCES:
        print(
            f"{source:16}{works[source]:5} of {total[source]:5}{works[source] / total[source]:6.0%}"
        )
    seconds = [r["seconds"] for r in supported]
    summary = {
        "split": args.split,
        "schemas": len(results),
        "supported": len(supported),
        "by_source": {s: [works[s], total[s]] for s in SOURCES},
        "random_texts": sum(r["checked"] for r in supported),
        "wrong_texts": sum(r["wrong"] for r in supported),
        "compile_ms": {f"p{q}": 1000 * float(np.percentile(seconds, q)) for q in (50, 90, 99, 100)},
        "refused": Counter(r["refused"] for r in results if "refused" in r).most_common(),
    }
    print({k: v for k, v in summary.items() if k != "by_source"})
    return summary


def judge(text: str, schema: object, stopped: bool) -> str:
    """What a program that needs the value would experience."""
    check = validator(schema, formats=False)

    def verdict(text: str) -> str:
        try:
            return "valid" if check.is_valid(json.loads(text)) else "breaks the schema"
        except ValueError:
            return "not JSON" if stopped else "cut off"

    found = verdict(text)
    fenced = re.fullmatch(r"\s*```(?:json)?\n(.*?)\n?```\s*", text, re.DOTALL)
    if found == "not JSON" and fenced:
        return f"{verdict(fenced[1])}, in a code fence"
    return found


def generate(args: argparse.Namespace) -> dict:
    text = Text(Tokenizer.from_file(str(args.model / "tokenizer.json")))
    model = Qwen2.load(args.model, args.device, torch.float16)
    executor = TorchExecutor(model, args.blocks, BLOCK)
    vocabulary = Vocabulary(
        token_bytes(text.tokenizer, model.config.vocab_size),
        text.stop_tokens,
        text.encode,
        model.device,
    )
    rows = load(args.split)
    random.Random(0).shuffle(rows)
    chosen = []
    for source, written in rows:
        prompt = text.chat_prompt([{"role": "user", "content": f"{PROMPT}\n\n{written}"}])
        if len(chosen) < max(args.counts) and len(prompt) <= args.prompt_tokens:
            try:
                rules = Rules(Grammar(json.loads(written)), vocabulary)
            except Unsupported:
                continue
            chosen.append((source, json.loads(written), prompt, rules))

    def run(mode: str, concurrency: int, count: int) -> tuple[float, list[Request]]:
        config = SchedulerConfig(max_running=concurrency, draft_tokens=MODES[mode])
        requests = [
            Request(i, prompt, args.new_tokens, stop_tokens=text.stop_tokens,
                    guide=None if mode == "free" else Guide(rules, len(prompt)))
            for i, (_, _, prompt, rules) in enumerate(chosen[:count])
        ]  # fmt: skip
        executor.restart_clock()
        done = Engine(executor, KVCache(args.blocks, BLOCK), config).run(requests).requests
        return max(r.finished_at for r in done), sorted(done, key=lambda r: r.id)

    results, answers = [], {}
    for concurrency, count in zip(args.concurrency, args.counts, strict=True):
        for mode in MODES:
            run(mode, concurrency, min(count, 4))  # warm-up
        speeds: dict[str, list[float]] = {mode: [] for mode in MODES}
        last = {}
        for i in range(args.rounds):
            for mode in [*MODES][i % 3 :] + [*MODES][: i % 3]:
                for _, _, _, rules in chosen:  # each round works out its masks again
                    rules.missing.clear()
                    rules.proposals.clear()
                seconds, last[mode] = run(mode, concurrency, count)
                speeds[mode].append(sum(len(r.output) for r in last[mode]) / seconds)
        for mode in MODES:
            written = ["".join(text.pieces(r.output)) for r in last[mode]]
            verdicts = Counter(
                judge(w, schema, stopped=r.output[-1] in text.stop_tokens)
                for w, r, (_, schema, _, _) in zip(written, last[mode], chosen, strict=False)
            )
            answers[f"{mode}, {concurrency} at once"] = written
            guessed = sum(r.guessed_tokens for r in last[mode])
            row = {
                "mode": mode,
                "concurrency": concurrency,
                "requests": count,
                "tokens_per_s": speeds[mode],
                "output_tokens": sum(len(r.output) for r in last[mode]),
                "reached_the_limit": sum(len(r.output) == args.new_tokens for r in last[mode]),
                "right_guesses": sum(r.accepted_tokens for r in last[mode]) / max(guessed, 1),
                "accepted_tokens": sum(r.accepted_tokens for r in last[mode]),
                "same_as_enforced": sum(
                    a.output == b.output for a, b in zip(last[mode], last["enforced"], strict=True)
                ),
                "verdicts": dict(verdicts.most_common()),
            }
            results.append(row)
            print(f"{mode:9}{concurrency:3} at once {np.median(speeds[mode]):6.0f} tok/s", row)
    sources = Counter(source for source, *_ in chosen)
    return {"schemas": sources, "new_tokens": args.new_tokens, "rows": results, "answers": answers}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["coverage", "generate"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--blocks", type=int, default=32_768 // BLOCK)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[8, 1])
    parser.add_argument("--counts", type=int, nargs="+", default=[200, 24])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.what == "coverage":
        result = {"environment": environment("cpu"), **coverage(args)}
    else:
        result = {"environment": environment(args.device), **generate(args)}
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
