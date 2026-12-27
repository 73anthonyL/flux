"""Offline throughput against Hugging Face's continuous batching, on the same weights.

Every request is there from the start and generates the same number of tokens. Prompts are random
tokens, not text. Runs alternate between the engines, so background load falls on both. Hugging
Face's engine also pages its KV cache and mixes prompts with decodes, but attends through a dense
mask over the whole cache. Where two outputs split, that position is evaluated again in float32
to see how close the choice was.

    python bench/compare_hf.py --device mps --out results/m1_vs_hf.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from common import environment, load

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.scheduler import Request, SchedulerConfig
from flux.workload import Lengths

BLOCK = 16


def hugging_face_twin(model: Qwen2):
    """Hugging Face's Qwen2 using the very same weight tensors."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    c = model.config
    config = Qwen2Config(
        vocab_size=c.vocab_size,
        hidden_size=c.hidden_size,
        num_hidden_layers=c.num_layers,
        num_attention_heads=c.num_heads,
        num_key_value_heads=c.num_kv_heads,
        intermediate_size=c.intermediate_size,
        rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},
        rms_norm_eps=c.rms_norm_eps,
        tie_word_embeddings=c.tie_word_embeddings,
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        twin = Qwen2ForCausalLM(config)
    twin.load_state_dict(model.w, strict=False, assign=True)
    twin.tie_weights()
    with torch.device(model.device):  # its frequencies are computed, not loaded
        twin.model.rotary_emb = type(twin.model.rotary_emb)(config)
    return twin.eval()


@torch.no_grad()
def explain_splits(
    model: Qwen2, prompts: list[list[int]], flux: list[list[int]], other: list[list[int]]
) -> list[dict]:
    """For each pair of outputs that differ: how far apart were the two choices, really?

    The judge is Hugging Face's own forward pass over the shared prefix, once in the precision
    that was measured and once in float32 with the same weights. A gap in float32 far below the
    typical gap between the two likeliest tokens is a near tie, which rounding can turn around.
    A large one means that an engine has a bug.
    """
    pairs = [(i, a, b) for i, (a, b) in enumerate(zip(flux, other, strict=True)) if a != b]
    if not pairs:
        return []
    exact = Qwen2(model.config, {name: w.float() for name, w in model.w.items()})
    measured, judge = hugging_face_twin(model), hugging_face_twin(exact)
    splits = []
    for i, a, b in pairs:
        at = next(j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        tokens = torch.tensor([prompts[i] + a[:at]], device=model.device)
        low, full = (m(tokens, logits_to_keep=at + 1).logits[0].float() for m in (measured, judge))
        best = full.topk(2)
        gaps = best.values[:, 0] - best.values[:, 1]
        splits.append(
            {
                "request": i,
                "token": at,
                "flux_minus_other_float32": (full[-1, a[at]] - full[-1, b[at]]).item(),
                "flux_minus_other_measured": (low[-1, a[at]] - low[-1, b[at]]).item(),
                "typical_gap_float32": gaps.median().item(),
                "both_in_top_two": {a[at], b[at]} == set(best.indices[-1].tolist()),
            }
        )
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--step-tokens", type=int, default=512)
    parser.add_argument("--kv-tokens", type=int, default=16_384)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import ContinuousBatchingConfig, GenerationConfig

    model = load(args.model, args.device, torch.float16)
    twin = hugging_face_twin(model)
    rng = np.random.default_rng(0)
    lengths = Lengths(200, 0.7, 16, 1000).sample(rng, args.requests)
    prompts = [rng.integers(model.config.vocab_size, size=n).tolist() for n in lengths]

    def flux() -> list[list[int]]:
        blocks = args.kv_tokens // BLOCK
        settings = SchedulerConfig(max_running=args.requests, max_step_tokens=args.step_tokens)
        engine = Engine(TorchExecutor(model, blocks, BLOCK), KVCache(blocks, BLOCK), settings)
        run = engine.run([Request(i, p, args.new_tokens) for i, p in enumerate(prompts)])
        return [r.output for r in sorted(run.requests, key=lambda r: r.id)]

    def hugging_face() -> list[list[int]]:
        out = twin.generate_batch(
            prompts,
            generation_config=GenerationConfig(
                max_new_tokens=args.new_tokens, do_sample=False, eos_token_id=-1, pad_token_id=0
            ),
            continuous_batching_config=ContinuousBatchingConfig(
                page_size=BLOCK,
                num_blocks=args.kv_tokens // BLOCK,
                max_batch_tokens=args.step_tokens,
                max_requests_per_batch=args.requests,
            ),
            progress_bar=False,
        )
        order = sorted(out, key=lambda key: int(key.rsplit("_", 1)[-1]))
        return [list(out[key].generated_tokens) for key in order]

    engines = {"flux": flux, "hugging face": hugging_face}
    seconds: dict[str, list[float]] = {name: [] for name in engines}
    outputs = {}
    for r in range(args.rounds + 1):
        for name, engine in engines.items():
            start = time.perf_counter()
            outputs[name] = engine()
            if r:  # the first round is a warm-up
                seconds[name].append(time.perf_counter() - start)
            gc.collect()
    made = args.requests * args.new_tokens
    counts = {name: sum(map(len, out)) for name, out in outputs.items()}
    if set(counts.values()) != {made}:
        raise RuntimeError(f"engines produced different amounts of work: {counts}")
    same = sum(a == b for a, b in zip(*outputs.values(), strict=True))
    for name, times in seconds.items():
        print(f"{name:14}{made / np.median(times):8.0f} tok/s   runs: {np.round(times, 2)}")
    print(f"identical outputs: {same} of {args.requests}")
    splits = explain_splits(model, prompts, outputs["flux"], outputs["hugging face"])
    for s in splits:
        print(
            f"  request {s['request']} splits at token {s['token']}: the choices are "
            f"{abs(s['flux_minus_other_float32']):.4f} apart in float32, typically "
            f"{s['typical_gap_float32']:.4f}; the two likeliest: {s['both_in_top_two']}"
        )
    args.out.write_text(
        json.dumps(
            {
                "environment": environment(args.device),
                "settings": {k: str(v) for k, v in vars(args).items()},
                "seconds": seconds,
                "output_tokens": made,
                "identical_outputs": same,
                "splits": splits,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
