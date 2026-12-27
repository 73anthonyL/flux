"""Offline throughput against Hugging Face's continuous batching, on the same weights.

Every request is there from the start and generates the same number of tokens. Runs alternate
between the engines, so background load falls on both. Hugging Face's engine also pages its KV
cache and mixes prompts with decodes, but attends through a dense mask over the whole cache.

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
    args.out.write_text(
        json.dumps(
            {
                "environment": environment(args.device),
                "settings": {k: str(v) for k, v in vars(args).items()},
                "seconds": seconds,
                "output_tokens": made,
                "identical_outputs": same,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
