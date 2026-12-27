"""What it saves and costs to split a model over two GPUs.

    python bench/parallel.py run --model DIR --gpus 1 2 --out results/t4_parallel.json
    python bench/parallel.py predict --model DIR --gpus 1 2 --out results/t4_predicted.json

Decode steps for several numbers of requests, a long prompt read 512 tokens at a time, and the sums
between the GPUs on their own. A second GPU halves what each has to read and compute. It does not
shorten the launching of a step, and it adds two sums per layer.
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from capacity import step_models
from common import environment
from fourbit import blocks_for, decode, milliseconds

from flux import parallel
from flux.config import ModelConfig
from flux.cost_model import CostModel, StepShape
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Request, SchedulerConfig

BLOCK = 16
CHUNK = 512
PROMPT = 2048
QUESTIONS = [
    "Why is the sky blue?",
    "What does a hash table do?",
    "Write a haiku about rain.",
    "Explain inflation to a child.",
    "How do vaccines work?",
    "Name three uses of copper.",
    "What is the capital of Australia?",
    "Write a Python function that reverses a list.",
]


def add_up(folder: str, device: str, rank: int, gpus: int, sizes: list[tuple], out: str) -> None:
    parallel.join(folder, device, rank, gpus)
    took = []
    for size in sizes:
        x = torch.zeros(size, dtype=torch.float16 if device == "cuda" else torch.float32)
        x = x.to(device)
        took.append(milliseconds(lambda x=x: dist.all_reduce(x), device))
    if rank == 0:
        Path(out).write_text(json.dumps(took))
    dist.destroy_process_group()


def sums(config: ModelConfig, device: str, gpus: int) -> list[dict]:
    """How long one sum takes, for as many tokens as a step may have."""
    tokens = [1, 4, 16, 64, 256, CHUNK]
    folder, context = tempfile.mkdtemp(), get_context("spawn")
    sizes = [(n, config.hidden_size) for n in tokens]
    out = f"{folder}/milliseconds.json"
    processes = [
        context.Process(target=add_up, args=(folder, device, rank, gpus, sizes, out))
        for rank in range(gpus)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    took = json.loads(Path(out).read_text())
    return [{"tokens": n, "milliseconds": ms} for n, ms in zip(tokens, took, strict=True)]


def read_prompt(executor: TorchExecutor, rounds: int) -> list[float]:
    """Seconds for each chunk of a long prompt."""
    rows = []
    for i in range(rounds + 1):
        rng = np.random.default_rng(i)
        text = rng.integers(0, executor.model.config.vocab_size, PROMPT).tolist()
        cache = KVCache(PROMPT // BLOCK + 1, BLOCK, prefix_caching=False)
        config = SchedulerConfig(max_step_tokens=CHUNK)
        run = Engine(executor, cache, config).run([Request(0, text, 1)])
        rows.append([s.duration for s in run.steps])
    return np.median(rows[1:], axis=0).tolist()


def answers(executor: TorchExecutor, path: Path) -> list[dict]:
    """What the model says, to see that the shares are put together correctly."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    form = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    requests = [
        Request(i, tokenizer.encode(form.format(q)).ids, 48) for i, q in enumerate(QUESTIONS)
    ]
    run = Engine(executor, KVCache(64, BLOCK), SchedulerConfig()).run(requests)
    done = sorted(run.requests, key=lambda r: r.id)
    return [
        {"question": q, "tokens": r.output, "answer": tokenizer.decode(r.output)}
        for q, r in zip(QUESTIONS, done, strict=True)
    ]


def measure(args: argparse.Namespace) -> dict:
    config = ModelConfig.from_hf(args.model)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    result: dict = {"environment": environment(args.device), "runs": []}
    if max(args.gpus) > 1:
        result["sums"] = sums(config, args.device, max(args.gpus))
        print(result["sums"], flush=True)
    for gpus in args.gpus:
        if gpus > 1:
            model, others = parallel.load(args.model, args.device, dtype, gpus)
        else:
            model, others = Model.load(args.model, args.device, dtype), None
        blocks = max(blocks_for(args.counts, args.prompt + args.new_tokens), PROMPT // BLOCK + 1)
        executor = TorchExecutor(model, blocks, BLOCK, others=others)
        row = {"gpus": gpus, "gb_per_gpu": sum(w.nbytes for w in model.w.values()) / 1e9}
        row["answers"] = answers(executor, args.model)
        row["prompt_chunks"] = read_prompt(executor, args.rounds)
        print(gpus, "GPUs", f"{row['gb_per_gpu']:.2f} GB each", row["prompt_chunks"], flush=True)
        row["steps"] = []
        result["runs"].append(row)
        for step in decode(executor, args.counts, args.prompt, args.new_tokens, args.rounds):
            row["steps"].append(step)
            print(step["requests"], f"{1e3 * np.median(step['seconds']):.1f} ms", flush=True)
            args.out.write_text(json.dumps(result, indent=1))
        if others:
            others.close()
        del model, executor
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if len(result["runs"]) > 1:
        texts = [[a["tokens"] for a in run["answers"]] for run in result["runs"]]
        same = sum(a == b for a, b in zip(*texts[:2], strict=True))
        print(f"{same} of {len(QUESTIONS)} answers are the same")
    return result


def predict(args: argparse.Namespace) -> dict:
    """From steps of the 1.5B model on one T4. What the sums take is a guess."""
    hardware = step_models(args.hardware)["roofline"].hardware
    rows = []
    for gpus in args.gpus:
        cost = CostModel(ModelConfig.from_hf(args.model).split(gpus), hardware)
        history = args.prompt + args.new_tokens // 2
        steps = [StepShape(n, history, n * history, (), n) for n in args.counts]
        chunks = [
            StepShape(0, 0, 0, ((CHUNK, end),), int(end == PROMPT))
            for end in range(CHUNK, PROMPT + 1, CHUNK)
        ]
        rows.append({"gpus": gpus, "prompt_chunks": [cost.step_time(s) for s in chunks]})
        rows[-1]["steps"] = [
            {"requests": n, "seconds": cost.step_time(s), "parts": cost.breakdown(s)}
            for n, s in zip(args.counts, steps, strict=True)
        ]
        times = "  ".join(f"{s['requests']}: {1e3 * s['seconds']:.1f}" for s in rows[-1]["steps"])
        reading = 1e3 * sum(rows[-1]["prompt_chunks"])
        print(f"{gpus} GPUs, decode steps in ms: {times}; {PROMPT} prompt tokens: {reading:.0f} ms")
    return {"predicted": True, "hardware": str(args.hardware), "runs": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["run", "predict"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--hardware", type=Path, default=Path("results/t4_run3/hardware.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True)
    result = measure(args) if args.what == "run" else predict(args)
    result |= {"model": args.model.name, "prompt": args.prompt, "new_tokens": args.new_tokens}
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
