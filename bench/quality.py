"""What 4-bit weights cost in quality: the perplexity of the test split of WikiText-2.

    python bench/quality.py --model DIR --rounded ROUNDED_DIR --out results/t4_quality.json

The model reads windows of the text and has to give the next token a high probability. This is the
usual measure for rounded weights. The lines are joined with two newlines and cut into windows of
2,048 tokens, as in the papers on GPTQ and AWQ. All weights read the same windows, so the difference
is known more precisely than the perplexities themselves.

Three kinds of weights: float16, rounded to the nearest, and rounded by flux.gptq.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import environment
from fetch import fetch
from tokenizers import Tokenizer

from flux.model import Batch, KVPool, Model, PromptChunk
from flux.paged_attention import GatherAttention
from flux.quantized import FourBit

TEXT = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
BLOCK = 16


def test_split() -> str:
    import pyarrow.parquet as parquet

    table = parquet.read_table(fetch(TEXT, "wikitext/test.parquet", SHA256))
    return "\n\n".join(table["text"].to_pylist())


@torch.inference_mode()
def read(
    model: Model, window: torch.Tensor, pool: KVPool, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The surprise at each token after the first, and the token that seemed likeliest."""
    surprise, likeliest = [], []
    for begin in range(0, len(window) - 1, step):
        end = min(begin + step, len(window) - 1)
        places = torch.arange(begin, end, device=model.device)
        blocks = torch.arange(math.ceil(end / BLOCK), device=model.device, dtype=torch.int32)
        later = torch.arange(len(blocks) * BLOCK, device=model.device) > places[:, None]
        mask = torch.zeros(later.shape, dtype=model.dtype, device=model.device)
        chunk = PromptChunk(0, end - begin, blocks, mask.masked_fill_(later, float("-inf")))
        batch = Batch(window[begin:end], places, places, None, 0, None, [chunk])
        logits = model.forward(batch, pool, GatherAttention(BLOCK)).float()
        surprise.append(F.cross_entropy(logits, window[begin + 1 : end + 1], reduction="none"))
        likeliest.append(logits.argmax(-1))
    return torch.cat(surprise).cpu(), torch.cat(likeliest).cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rounded", type=Path, help="the same model, from flux.gptq")
    parser.add_argument("--only-this", action="store_true", help="the model as it was saved")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--windows", type=int, help="only the first ones")
    parser.add_argument("--step", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokens = Tokenizer.from_file(str(args.model / "tokenizer.json")).encode(test_split()).ids
    count = min(args.windows or len(tokens), len(tokens) // args.window)
    windows = torch.tensor(tokens[: count * args.window], device=args.device).view(count, -1)

    ways = {"float16": (args.model, 16), "nearest": (args.model, 4)}
    if args.only_this:
        ways = {"as saved": (args.model, 16)}
    if args.rounded:
        ways["gptq"] = (args.rounded, 4)
    rows, surprise, likeliest = [], {}, {}
    first = next(iter(ways))  # the others are compared with it
    for way, (path, bits) in ways.items():
        model = Model.load(path, args.device, torch.float16, bits)
        pool = KVPool(
            model.config, math.ceil(args.window / BLOCK), BLOCK, model.dtype, model.device
        )
        size = sum(w.bytes if isinstance(w, FourBit) else w.nbytes for w in model.w.values())
        found = [read(model, window, pool, args.step) for window in windows]
        surprise[way], likeliest[way] = (torch.stack(x) for x in zip(*found, strict=True))
        del model, pool
        gc.collect()
        worse = (surprise[way] - surprise[first]).double().mean(1).numpy()  # by window
        rows.append(
            {
                "weights": way,
                "gigabytes": size / 1e9,
                "perplexity": surprise[way].double().mean().exp().item(),
                "times_the_first": float(np.exp(worse.mean())),
                "standard_error": float(worse.std(ddof=1) / count**0.5) if count > 1 else None,
                "same_likeliest_token": (likeliest[way] == likeliest[first]).double().mean().item(),
            }
        )
        print(rows[-1], flush=True)
    args.out.parent.mkdir(exist_ok=True)
    result = {
        "environment": environment(args.device),
        "model": args.model.name,
        "window": args.window,
        "windows": count,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
