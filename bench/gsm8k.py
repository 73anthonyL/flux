"""Teaches a model to solve grade school math by trial and error, with flux writing the attempts.

    python bench/gsm8k.py speed --model DIR --out results/t4_rollouts.json
    python bench/gsm8k.py train --model DIR --out results/t4_gsm8k.json

GSM8K (arXiv 2110.14168) has 7,473 questions to learn from and 1,319 to be tested on. 256 of the
first are put aside to choose settings with. The test questions are asked twice, once before and
once after the training, and nothing is ever chosen by them.

An answer is right if the number in its last box is, or its last number if it has no box. That holds
before and after the training, so a model cannot gain by only learning where to write its answer.

`speed` has flux and Hugging Face write the same number of attempts at the same questions, in turns
on the same weights. `generate` is what most training programs call by default. It has to wait for
the longest answer of every batch, so it runs with several sizes.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from common import environment
from fetch import fetch

from flux.chat import Text
from flux.model import Model
from flux.training import Policy, Trainer, Writer

COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
FILES = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
ASK = "\nPlease reason step by step, and put your final answer within \\boxed{}."
"""What the authors of Qwen2.5 recommend for math."""
PUT_ASIDE = 256
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
BOX = "\\boxed{"


def questions(part: str) -> list[dict]:
    url = f"https://raw.githubusercontent.com/openai/grade-school-math/{COMMIT}"
    path = fetch(f"{url}/grade_school_math/data/{part}.jsonl", f"gsm8k-{part}.jsonl", FILES[part])
    return [json.loads(line) for line in path.read_text().splitlines()]


def in_box(text: str) -> str | None:
    """What the last complete box holds. It may have braces of its own."""
    at = len(text)
    while (at := text.rfind(BOX, 0, at)) >= 0:
        depth = 1
        for i, c in enumerate(text[at + len(BOX) :], at + len(BOX)):
            depth += (c == "{") - (c == "}")
            if not depth:
                return text[at + len(BOX) : i]
    return None


def number(text: str) -> float | None:
    """The last number of the last box, or of the text if it has no box with a number."""
    for place in (in_box(text), text):
        if found := NUMBER.findall(place or ""):
            return float(found[-1].replace(",", ""))
    return None


def solution(question: dict) -> float:
    return float(question["answer"].split("####")[1].strip().replace(",", ""))


class School:
    """The questions as tokens, and what judges the answers."""

    def __init__(self, model: Path) -> None:
        self.text = Text.load(model)
        train, self.test = questions("train"), questions("test")
        random.Random(0).shuffle(train)
        self.aside, self.train = train[:PUT_ASIDE], train[PUT_ASIDE:]

    def prompt(self, question: dict) -> list[int]:
        return self.text.chat_prompt([{"role": "user", "content": question["question"] + ASK}])

    def read(self, tokens: list[int]) -> str:
        return self.text.tokenizer.decode(tokens, skip_special_tokens=True)

    def right(self, question: dict, tokens: list[int]) -> bool:
        return number(self.read(tokens)) == solution(question)

    def grade(self, writer: Writer, asked: list[dict], most_tokens: int) -> dict:
        """One answer to each question, always the likeliest token."""
        prompts, start = [self.prompt(q) for q in asked], time.perf_counter()
        answers = writer.write(prompts, 1, most_tokens, self.text.stop_tokens, temperature=0.0)
        seconds = time.perf_counter() - start
        right = [self.right(q, a.tokens) for q, a in zip(asked, answers, strict=True)]
        return {
            "accuracy": float(np.mean(right)),
            "right": "".join("01"[r] for r in right),
            "boxed": float(np.mean([in_box(self.read(a.tokens)) is not None for a in answers])),
            "ended": float(np.mean([a.ended for a in answers])),
            "tokens": sum(len(a.tokens) for a in answers),
            "seconds": seconds,
            "examples": [self.read(a.tokens) for a in answers[:5]],
        }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    school = School(args.model)
    model = Model.load(args.model, args.device, torch.float16)
    policy = Policy(model, rank=args.rank, alpha=2.0 * args.rank, seed=args.seed)
    writer = Writer(model, args.kv_tokens, args.at_once)
    trainer = Trainer(policy, writer, args.rate, tokens_at_once=args.tokens_at_once)
    result = {
        "environment": environment(args.device),
        "settings": {k: str(v) for k, v in vars(args).items()},
        "rounds": [],
        "aside": {},
    }

    def keep() -> None:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, indent=1))

    def grade(name: str, asked: list[dict]) -> dict:
        grades = school.grade(writer, asked[: args.most_graded], args.most_tokens)
        print(f"{name}: {grades['accuracy']:.1%} right, {grades['ended']:.1%} ended", flush=True)
        return grades

    if not args.no_test:
        result["before"] = grade("test before", school.test)
    draw = random.Random(f"questions {args.seed}")
    start = time.perf_counter()
    for n in range(args.rounds):
        if n % args.grade_every == 0:
            result["aside"][n] = grade(f"put aside, round {n}", school.aside)
        asked = draw.sample(school.train, args.questions)
        prompts, clock = [school.prompt(q) for q in asked], [time.perf_counter()]
        answers = writer.write(
            prompts,
            args.times,
            args.most_tokens,
            school.text.stop_tokens,
            seed=args.seed * 100_000 + n,
            report=args.times,
        )
        clock.append(time.perf_counter())
        rewards = [float(school.right(asked[a.question], a.tokens)) for a in answers]
        clock.append(time.perf_counter())
        report = trainer.learn(prompts, answers, rewards)
        clock.append(time.perf_counter())
        seconds = dict(zip(("write", "judge", "learn"), np.diff(clock).tolist(), strict=True))
        result["rounds"].append(vars(report) | {"seconds": seconds})
        result["minutes"] = (time.perf_counter() - start) / 60
        keep()
        apart = f"{report.mismatch:.4f}" if report.mismatch is not None else "-"
        print(
            f"round {n}: {report.reward:.3f} right, {report.tokens} tokens, {report.ended:.0%} "
            f"ended, {report.answers_used} used, apart {apart}, gradient {report.gradient}, "
            + ", ".join(f"{k} {v:.1f} s" for k, v in seconds.items()),
            flush=True,
        )
    result["aside"][args.rounds] = grade("put aside, at the end", school.aside)
    if not args.no_test:
        result["after"] = grade("test after", school.test)
    if args.device == "cuda":
        result["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    keep()
    policy.save(args.out.with_suffix(""), base=args.name)


def speed(args: argparse.Namespace) -> None:
    from compare_hf import hugging_face_twin
    from transformers import ContinuousBatchingConfig, GenerationConfig

    school = School(args.model)
    model = Model.load(args.model, args.device, torch.float16)
    asked = random.Random(0).sample(school.train, args.questions)
    prompts, ends = [school.prompt(q) for q in asked], sorted(school.text.stop_tokens)
    everyone = [p for p in prompts for _ in range(args.times)]
    twin = hugging_face_twin(model)
    plain, adapted = (Writer(model, args.kv_tokens, args.at_once) for _ in range(2))
    adapted.use(Policy(model, rank=args.rank).adapter())

    def flux(writer: Writer, seed: int) -> list[int]:
        answers = writer.write(
            prompts, args.times, args.most_tokens, school.text.stop_tokens, seed=seed
        )
        return [len(a.tokens) for a in answers]

    sampling = {
        "max_new_tokens": args.most_tokens,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "eos_token_id": ends,
        "pad_token_id": ends[0],
    }

    @torch.inference_mode()
    def generate(size: int, seed: int) -> list[int]:
        """Prompts of similar length together, filled up at the front."""
        torch.manual_seed(seed)
        lengths, order = [], sorted(everyone, key=len)
        for at in range(0, len(order), size):
            some = order[at : at + size]
            width = max(map(len, some))
            tokens = torch.tensor([[ends[0]] * (width - len(p)) + p for p in some])
            seen = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in some])
            out = twin.generate(
                tokens.to(model.device),
                attention_mask=seen.to(model.device),
                generation_config=GenerationConfig(**sampling),
            )
            ended = torch.isin(out[:, width:], torch.tensor(ends, device=out.device)).int()
            first = torch.where(ended.any(1), ended.argmax(1) + 1, ended.shape[1])
            lengths += first.tolist()
        return lengths

    def continuous(seed: int) -> list[int]:
        torch.manual_seed(seed)
        out = twin.generate_batch(
            everyone,
            generation_config=GenerationConfig(**sampling),
            continuous_batching_config=ContinuousBatchingConfig(
                page_size=16,
                num_blocks=args.kv_tokens // 16,
                max_batch_tokens=1024,
                max_requests_per_batch=args.at_once,
            ),
            progress_bar=False,
        )
        return [len(answer.generated_tokens) for answer in out.values()]

    versions = {
        "flux": lambda seed: flux(plain, seed),
        "flux with an adapter": lambda seed: flux(adapted, seed),
        **{f"generate, {n} at once": lambda seed, n=n: generate(n, seed) for n in args.batches},
        "Hugging Face's continuous batching": continuous,
    }
    runs: dict[str, list[dict]] = {name: [] for name in versions}
    for seed in range(args.turns + 1):
        for name, version in versions.items():
            start = time.perf_counter()
            try:
                lengths = version(seed)
            except torch.cuda.OutOfMemoryError:
                print(f"{name}: does not fit")
                continue
            finally:
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            seconds = time.perf_counter() - start
            if len(lengths) != len(everyone):
                raise RuntimeError(f"{name} gave {len(lengths)} answers, not {len(everyone)}")
            if seed:  # the first turn is a warm-up
                runs[name].append({"seconds": seconds, "tokens": sum(lengths)})
                print(f"{name:36}{sum(lengths) / seconds:8.0f} tokens/s {seconds:7.1f} s")
    rates = {
        name: float(np.median([r["tokens"] / r["seconds"] for r in some]))
        for name, some in runs.items()
        if some
    }
    result = {
        "environment": environment(args.device),
        "settings": {k: str(v) for k, v in vars(args).items()},
        "answers": len(everyone),
        "tokens_per_s": rates,
        "runs": runs,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["train", "speed"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", default="", help="of the model, for the saved adapter")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--questions", type=int, default=32, help="in every round")
    parser.add_argument("--times", type=int, default=8, help="that each is answered")
    parser.add_argument("--most-tokens", type=int, default=512)
    parser.add_argument("--kv-tokens", type=int, default=131_072)
    parser.add_argument("--at-once", type=int, default=256)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tokens-at-once", type=int, default=16_384)
    parser.add_argument("--grade-every", type=int, default=20)
    parser.add_argument("--most-graded", type=int, help="questions, to try things out")
    parser.add_argument("--no-test", action="store_true", help="for choosing the settings")
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "speed": speed}[args.what](args)


if __name__ == "__main__":
    main()
