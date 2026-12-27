"""Does the model call the right function with the right arguments, and do the rules help?

The tasks are the single-turn Python ones of the Berkeley Function Calling Leaderboard (BFCL v4,
Apache 2.0), judged by its own checker. These are not official scores: only some categories are
here, and flux runs the model.

    python bench/calls.py --model DIR --device cuda --out results/t4_calls.json

With greedy decoding, and the tools in the format that Qwen2.5 was trained on:

    free       the model writes what it likes, and calls are read from the text afterwards
    held       from the token that announces a call, tokens that break the schema are ruled out
    guessing   also, text that the schema makes certain is offered as guesses
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import types
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import jsonschema
import torch
from common import environment
from tokenizers import Tokenizer

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.scheduler import Request, SchedulerConfig
from flux.server import Formats, Text

PACKAGE = (
    "https://files.pythonhosted.org/packages/ba/41/"
    "ed458527c770c50225b60bae3b0c3444b26804ee455fa2d8f187018d2cb2/"
    "bfcl_eval-2026.3.23-py3-none-any.whl"
)
SHA256 = "3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"
FOLDER = Path.home() / ".cache/flux/bfcl"
CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LIVE = ["live_simple", "live_multiple", "live_irrelevance"]
MODES = {"free": 0, "held": 0, "guessing": 8}  # the most guesses at a time
TYPES = {"dict": "object", "float": "number", "tuple": "array"}  # Python's names for JSON's types
BLOCK = 16


def benchmark() -> Path:
    """The official package, without the libraries that only its other parts need."""
    if not FOLDER.exists():
        with urllib.request.urlopen(PACKAGE, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("the benchmark is not the file that was expected")
        FOLDER.mkdir(parents=True)
        (FOLDER / "package.whl").write_bytes(data)
        zipfile.ZipFile(FOLDER / "package.whl").extractall(FOLDER)
    sys.path.append(str(FOLDER))
    # The checker looks up whether a model replaces dots in names. The list of models imports the
    # libraries of every provider.
    config = types.ModuleType("bfcl_eval.constants.model_config")
    config.MODEL_CONFIG_MAPPING = {"flux": types.SimpleNamespace(underscore_to_dot=False)}
    sys.modules[config.__name__] = config
    return FOLDER / "bfcl_eval/data"


def json_schema(schema: object) -> object:
    """BFCL's schemas use some names of Python's types."""
    if isinstance(schema, list):
        return [json_schema(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    result = {key: json_schema(value) for key, value in schema.items()}
    if isinstance(name := schema.get("type"), str):
        result["type"] = TYPES.get(name, name)
        if name == "any":
            del result["type"]
    return result


def load(data: Path, category: str) -> list[dict]:
    def lines(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    name = f"BFCL_v4_{category}.json"
    answers = {}
    if "irrelevance" not in category:
        answers = {a["id"]: a["ground_truth"] for a in lines(data / "possible_answer" / name)}
    tasks = []
    for task in lines(data / name):
        (messages,) = task["question"]
        functions = [f | {"parameters": json_schema(f["parameters"])} for f in task["function"]]
        tasks.append(
            {
                "messages": messages,
                "functions": task["function"],
                "tools": [{"type": "function", "function": f} for f in functions],
                "answer": answers.get(task["id"]),
            }
        )
    return tasks


def read(written: str) -> list[dict] | None:
    """The calls in the text, or None if one of them cannot be read."""
    calls = []
    for part in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", written, re.DOTALL):
        try:
            call = json.loads(part)
            calls.append({"name": call["name"], "arguments": call["arguments"]})
        except (ValueError, KeyError, TypeError):
            return None
    return calls


def matches(call: dict, offered: list[dict]) -> bool:
    """Whether the call names an offered function, with arguments that match its schema."""
    for tool in offered:
        function = tool["function"]
        if function["name"] == call["name"] and isinstance(call["arguments"], dict):
            unknown = set(call["arguments"]) - set(function["parameters"].get("properties", {}))
            validator = jsonschema.Draft202012Validator(function["parameters"])
            return not unknown and validator.is_valid(call["arguments"])
    return False


def judge(written: str, task: dict, category: str) -> str:
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    calls = read(written)
    if task["answer"] is None:  # no function fits, so the model should not call any
        return "called a function" if calls else "right"
    if calls is None:
        return "not readable"
    if not calls:
        return "no call"
    if not all(isinstance(call["arguments"], dict) for call in calls):
        return "arguments are not an object"
    found = [{call["name"]: call["arguments"]} for call in calls]
    verdict = ast_checker(
        task["functions"], found, task["answer"], Language.PYTHON, category, "flux"
    )
    return "right" if verdict["valid"] else verdict["error_type"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES + LIVE)
    parser.add_argument("--modes", nargs="+", default=[*MODES], choices=[*MODES])
    parser.add_argument("--tasks", type=int, help="only the first tasks of each category")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=65_536 // BLOCK)
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = benchmark()
    text = Text(Tokenizer.from_file(str(args.model / "tokenizer.json")))
    model = Qwen2.load(args.model, args.device, torch.float16)
    executor = TorchExecutor(model, args.blocks, BLOCK)
    formats = Formats(text, model.config.vocab_size, model.device)

    def run(tasks: list[dict], mode: str) -> tuple[list[Request], float, float]:
        """The answers, and the seconds for compiling the schemas and for generating."""
        done, compiling, generating = [], 0.0, 0.0
        for i in range(0, len(tasks), 2 * args.concurrency):  # the masks of all would not fit
            began, requests = time.perf_counter(), []
            for task in tasks[i : i + 2 * args.concurrency]:
                prompt = text.chat_prompt(task["messages"], task["tools"])
                guide = None
                if mode != "free":
                    formats.rules.clear()
                    guide = formats.calls(task["tools"], required=False, prompt_tokens=len(prompt))
                requests.append(
                    Request(
                        len(requests),
                        prompt,
                        args.new_tokens,
                        stop_tokens=text.stop_tokens,
                        guide=guide,
                    )
                )
            compiling += time.perf_counter() - began
            config = SchedulerConfig(max_running=args.concurrency, draft_tokens=MODES[mode])
            executor.restart_clock()
            finished = Engine(executor, KVCache(args.blocks, BLOCK), config).run(requests).requests
            generating += max(r.finished_at for r in finished)
            done += sorted(finished, key=lambda r: r.id)
            for request in finished:
                request.guide = None  # frees its masks
        return done, compiling, generating

    rows, answers = [], {}
    for category in args.categories:
        tasks = load(data, category)[: args.tasks]
        for mode in args.modes:
            done, compiling, generating = run(tasks, mode)
            written = ["".join(text.pieces(r.output)) for r in done]
            verdicts = [judge(w, task, category) for w, task in zip(written, tasks, strict=True)]
            calls = [(c, t) for w, t in zip(written, tasks, strict=True) for c in read(w) or ()]
            row = {
                "category": category,
                "mode": mode,
                "tasks": len(tasks),
                "right": verdicts.count("right"),
                "verdicts": dict(Counter(verdicts).most_common()),
                "calls": len(calls),
                "calls_that_match_the_schema": sum(matches(c, t["tools"]) for c, t in calls),
                "reached_the_limit": sum(len(r.output) == args.new_tokens for r in done),
                "prompt_tokens": sum(len(r.prompt) for r in done),
                "output_tokens": sum(len(r.output) for r in done),
                "accepted_guesses": sum(r.accepted_tokens for r in done),
                "seconds_compiling": compiling,
                "seconds_generating": generating,
            }
            rows.append(row)
            answers[f"{category}, {mode}"] = written
            print(f"{category:18}{mode:9}{row['right']:5} of {len(tasks)} right", row, flush=True)
    args.out.parent.mkdir(exist_ok=True)
    result = {"environment": environment(args.device), "rows": rows, "answers": answers}
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
