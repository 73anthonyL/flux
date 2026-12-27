"""Do adapters that others trained reach the accuracy that they report, all in the same batches?

    python bench/published_adapters.py --model DIR --banking DIR --news DIR --data DIR \
        --out results/m1_published_adapters.json

Both are for Qwen2.5-0.5B-Instruct and come from Hugging Face. MuzammilAhmad/banking77-qwen2.5-0.5b-
lora sorts messages to a bank into 77 kinds, and 9mark9/fin-lora-news-qwen2.5-0.5b judges tweets
about companies. `--data` has the public test sets: `banking.csv` (PolyAI's banking_data/test.csv)
and `news.csv` (sent_valid.csv of zeroshot/twitter-financial-news-sentiment).

Every third request goes to the plain model, with the same task as the first adapter. Prompts and
the way to read the answers are those of the model cards.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
from common import environment

import flux.executor
from flux.adapters import Adapter, Bank
from flux.chat import Text
from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Request, SchedulerConfig
from flux.server import Formats

REPORTED = {"banking": 0.907, "news": 0.866, "plain model, banking": 0.252}
"""By the authors. The first and the last with 4-bit weights, by another program."""
SENTIMENTS = ("Bearish", "Bullish", "Neutral")


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def intent(answer: str) -> str | None:
    try:
        return json.loads(answer)["intent"]
    except (ValueError, KeyError, TypeError):
        return None


def compare_labels(
    model: Model, adapter: Adapter, text: Text, prompts: list[list[int]], labels: list[int]
) -> float:
    """The accuracy when only the first tokens of the three labels are compared, as the author does.
    A list of allowed texts also permits " B" and then "ear", which the adapter never learned."""
    first = torch.tensor([text.encode(" " + s)[0] for s in SENTIMENTS], device=model.device)
    bank = Bank(model.config, {"news": adapter}, 1, model.embed)
    settings = SchedulerConfig(max_running=32, max_adapters=1)
    executor = TorchExecutor(model, 2048, 16, bank=bank)
    original = flux.executor.choose
    flux.executor.choose = lambda logits, *_: first[logits[:, first].argmax(-1)]
    try:
        requests = [Request(i, prompt, 1, adapter="news") for i, prompt in enumerate(prompts)]
        run = Engine(executor, KVCache(2048, 16), settings).run(requests)
    finally:
        flux.executor.choose = original
    right = [first[labels[r.id]].item() == r.output[0] for r in run.requests]
    return sum(right) / len(right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--banking", type=Path, required=True)
    parser.add_argument("--news", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--most", type=int, default=10**9, help="of each kind of request")
    parser.add_argument("--running", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    text = Text.load(args.model)
    labels = json.loads((args.banking / "labels.json").read_text())
    system = (
        "You are an intent classifier for a banking customer-support assistant.\n"
        "Classify the user's message into exactly one of these intents:\n\n"
        + "\n".join(labels)
        + "\n\nRespond with JSON only, no other text, in this exact format:\n"
        '{"intent": "<one intent from the list above>"}'
    )
    template = json.loads((args.news / "prompt.json").read_text())["template"]
    rng = random.Random(0)
    messages, tweets = rows(args.data / "banking.csv"), rows(args.data / "news.csv")
    rng.shuffle(messages)
    rng.shuffle(tweets)

    def bank_prompt(message: str) -> list[int]:
        asked = [{"role": "system", "content": system}, {"role": "user", "content": message}]
        return text.chat_prompt(asked)

    model = Model.load(args.model, args.device, torch.float16)
    formats = Formats(text, model.config.vocab_size, model.device)
    wanted: list[tuple[str, str | None, list[int], int, str]] = []
    for row in messages[: args.most]:
        prompt = bank_prompt(row["text"])
        wanted.append(("banking", "banking", prompt, 30, row["category"]))
        wanted.append(("plain model, banking", None, prompt, 30, row["category"]))
    for row in tweets[: args.most]:
        prompt = text.encode(template.format(text=row["text"]))
        wanted.append(("news", "news", prompt, 8, " " + SENTIMENTS[int(row["label"])]))
    rng.shuffle(wanted)
    requests = [
        Request(
            i,
            prompt,
            most,
            adapter=adapter,
            stop_tokens=text.stop_tokens,
            # The author reads the likeliest of the three labels, not what the model would write.
            guide=formats.choice({"choice": [" " + s for s in SENTIMENTS]}, len(prompt))
            if kind == "news"
            else None,
        )
        for i, (kind, adapter, prompt, most, _) in enumerate(wanted)
    ]
    adapters = {
        name: Adapter.load(path, model.config, torch.float16)
        for name, path in (("banking", args.banking), ("news", args.news))
    }
    bank = Bank(model.config, adapters, 2, model.embed)
    settings = SchedulerConfig(max_running=args.running, max_adapters=2)
    engine = Engine(TorchExecutor(model, 4096, 16, bank=bank), KVCache(4096, 16), settings)
    together: Counter[int] = Counter()  # how many adapters each step uses
    bring = bank.bring
    bank.bring = lambda names: together.update([len(set(names))]) or bring(names)
    run = engine.run(requests)

    right: dict[str, list[bool]] = {}
    for request in run.requests:
        kind, _, _, _, expected = wanted[request.id]
        answer = text.tokenizer.decode(request.output)
        found = answer if kind == "news" else intent(answer)
        right.setdefault(kind, []).append(found == expected)
    result = {
        "environment": environment(args.device),
        "model": args.model.name,
        "seconds": max(r.finished_at for r in run.requests),
        "steps": len(run.steps),
        "steps_with_both_adapters": together[2],
        "prompt_tokens": sum(len(r.prompt) for r in requests),
        "cached_prompt_tokens": sum(r.cached_tokens for r in requests),
        "kinds": {
            kind: {
                "requests": len(found),
                "accuracy": sum(found) / len(found),
                "reported_by_the_author": REPORTED[kind],
            }
            for kind, found in sorted(right.items())
        },
    }
    del engine
    news = [(prompt, answer) for kind, _, prompt, _, answer in wanted if kind == "news"]
    result["news_comparing_only_the_labels"] = compare_labels(
        model,
        adapters["news"],
        text,
        [prompt for prompt, _ in news],
        [SENTIMENTS.index(answer.strip()) for _, answer in news],
    )
    print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
