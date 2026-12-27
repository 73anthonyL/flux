"""Does flux compute what Hugging Face computes, with the real weights of several models?

    python bench/architectures.py --models DIR [DIR ...] --out results/m1_architectures.json

In float32 on a CPU, where rounding decides next to nothing: the logits after a few short prompts
and a long one, and 60 greedy tokens for each short prompt. Then the same tokens in float16 on the
GPU, where some answers part because two tokens are nearly equally likely.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from common import environment

from flux.chat import Text
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Request, SchedulerConfig

ASKED = (
    "Why is the sky blue? Answer in two sentences.",
    "Write a haiku about rust.",
    "What is 17 * 23?",
    "Translate 'good morning' to French and Spanish.",
    "Name three rivers in Africa.",
    "Explain recursion to a child.",
    "Which is heavier, a kilogram of iron or of feathers?",
    "Write a limerick about a cat.",
)
TOKENS = 60


def engine(model: Model) -> Engine:
    settings = SchedulerConfig(max_step_tokens=256)
    return Engine(TorchExecutor(model, 200, 16), KVCache(200, 16), settings)


def last_logits(model: Model, prompt: list[int]) -> torch.Tensor:
    """After reading the prompt in chunks through the paged cache."""
    seen = []
    forward = model.forward
    model.forward = lambda *args: seen.append(forward(*args)) or seen[-1]
    try:
        engine(model).run([Request(0, prompt, 1)])
    finally:
        del model.forward
    return seen[-1][-1]


def greedy(model: Model, prompts: list[list[int]], stop: frozenset[int]) -> list[list[int]]:
    requests = [Request(i, p, TOKENS, stop_tokens=stop) for i, p in enumerate(prompts)]
    done = engine(model).run(requests).requests
    return [r.output for r in sorted(done, key=lambda r: r.id)]


def compare(path: Path, device: str, long_text: str) -> dict:
    from transformers import AutoModelForCausalLM

    text = Text.load(path)
    options = {"enable_thinking": False}  # only Qwen3 looks at this
    prompts = [text.chat_prompt([{"role": "user", "content": a}], (), options) for a in ASKED]
    long = text.encode(long_text)[:1000]

    reference = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    ends = {"eos_token_id": sorted(text.stop_tokens), "pad_token_id": 0}
    plain = {"do_sample": False, "repetition_penalty": 1.0}
    plain |= {"temperature": None, "top_p": None, "top_k": None}
    with torch.inference_mode():
        logits = [reference(torch.tensor([p])).logits[0, -1] for p in (*prompts, long)]
        answers = [
            reference.generate(torch.tensor([p]), max_new_tokens=TOKENS, **ends, **plain)[0]
            for p in prompts
        ]
    answers = [a[len(p) :].tolist() for a, p in zip(answers, prompts, strict=True)]
    del reference
    gc.collect()

    model = Model.load(path, "cpu", torch.float32)
    pairs = zip((*prompts, long), logits, strict=True)
    row = {
        "model": path.name,
        "architecture": json.loads((path / "config.json").read_text())["architectures"][0],
        "largest_logit_difference": max(
            (last_logits(model, p) - expected).abs().max().item() for p, expected in pairs
        ),
        "largest_logit": max(x.abs().max().item() for x in logits),
        "prompts": len(prompts),
        "same_in_float32": sum(map(list.__eq__, greedy(model, prompts, text.stop_tokens), answers)),
    }
    del model
    gc.collect()
    model = Model.load(path, device, torch.float16)
    half = greedy(model, prompts, text.stop_tokens)
    row["same_in_float16"] = sum(map(list.__eq__, half, answers))
    row["answers_in_float16"] = [text.tokenizer.decode(a) for a in half]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    long_text = Path(__file__).read_text()
    result = {"environment": environment(args.device), "models": []}
    for path in args.models:
        row = compare(path, args.device, long_text)
        result["models"].append(row)
        print({k: v for k, v in row.items() if k != "answers_in_float16"}, flush=True)
        args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
