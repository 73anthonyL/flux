"""Serve a workload in real time on flux or vLLM and record every token's arrival.

Both engines run in this process, with no HTTP in between, get the same requests at the same
times, use greedy sampling, and are scored by the same code. vLLM keeps its own batching
defaults; only the KV memory is matched.

    python bench/serve.py flux --model DIR --workload chat-heavy --out results/run.json
    python bench/serve.py vllm --model DIR --workload chat-heavy --out results/run.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from common import environment, load
from workloads import TARGET, WORKLOADS, make

from flux.config import ModelConfig
from flux.engine import Engine, Run
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.paged_attention import GatherAttention
from flux.scheduler import Policy, Request, SchedulerConfig

BLOCK = 16


def serve_flux(args: argparse.Namespace) -> tuple[Run, dict]:
    model = load(args.model, args.device, getattr(torch, args.dtype))
    blocks = TorchExecutor.blocks_that_fit(model.config, BLOCK, int(args.kv_gb * 1e9), 2)
    settings = SchedulerConfig(
        max_running=args.max_running,
        max_step_tokens=args.step_tokens,
        policy=Policy(args.policy),
        overlap=args.overlap,
    )
    attention = GatherAttention(BLOCK) if args.attention == "gather" else None
    executor = TorchExecutor(model, blocks, BLOCK, attention)

    def run(workload: str, seed: int) -> Run:
        executor.restart_clock()
        cache = KVCache(blocks, BLOCK, not args.no_prefix_cache)
        return Engine(executor, cache, settings).run(*make(workload, model.config.vocab_size, seed))

    run("smoke", seed=10_000)  # warm up kernels and the memory allocator
    return run(args.workload, args.seed), asdict(settings) | {
        "blocks": blocks,
        "block_size": BLOCK,
        "prefix_cache": not args.no_prefix_cache,
        "decode_attention": type(executor.decode_attention).__name__,
    }


def serve_vllm(args: argparse.Namespace) -> tuple[Run, dict]:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    options = {
        "dtype": "half",
        "kv_cache_memory_bytes": int(args.kv_gb * 1e9),
        "enable_prefix_caching": not args.no_prefix_cache,
        "max_model_len": args.max_model_len,
        "generation_config": "vllm",  # ignore the checkpoint's repetition penalty
    }
    if args.vllm_step_tokens:
        options["max_num_batched_tokens"] = args.vllm_step_tokens
    if args.attention_backend:
        options["attention_backend"] = args.attention_backend
    vocab = ModelConfig.from_hf(args.model).vocab_size

    async def run() -> Run:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=args.model, **options))

        async def play(workload: str, seed: int) -> Run:
            requests, on_finish = make(workload, vocab, seed)
            start, result = time.perf_counter(), Run()

            async def session(request: Request | None) -> None:
                while request is not None:
                    await asyncio.sleep(request.arrival - (time.perf_counter() - start))
                    stream = engine.generate(
                        request_id=f"{workload}-{request.id}",
                        prompt={"prompt_token_ids": request.prompt},
                        sampling_params=SamplingParams(
                            max_tokens=request.max_new_tokens,
                            temperature=0.0,
                            ignore_eos=True,
                            detokenize=False,
                            output_kind=RequestOutputKind.DELTA,
                        ),
                    )
                    async for output in stream:
                        now = time.perf_counter() - start
                        for token in output.outputs[0].token_ids:
                            request.tokens.append(token)
                            request.token_times.append(now)
                        request.cached_tokens = output.num_cached_tokens or 0
                    request.finished_at = request.token_times[-1]
                    result.requests.append(request)
                    request = on_finish(request)

            await asyncio.gather(*(session(r) for r in requests))
            return result

        try:
            await play("smoke", seed=10_000)
            return await play(args.workload, args.seed)
        finally:
            engine.shutdown()

    return asyncio.run(run()), options | {"vllm": vllm.__version__, "label": args.label}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["flux", "vllm"])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--workload", choices=WORKLOADS, default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--kv-gb", type=float, default=8.0)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    flux = parser.add_argument_group("flux only")
    flux.add_argument("--attention", choices=["auto", "gather"], default="auto")
    flux.add_argument("--policy", choices=[p.value for p in Policy], default="chunked")
    flux.add_argument("--step-tokens", type=int, default=512)
    flux.add_argument("--max-running", type=int, default=64)
    flux.add_argument("--overlap", action="store_true")
    other = parser.add_argument_group("vllm only")
    other.add_argument("--attention-backend")
    other.add_argument("--vllm-step-tokens", type=int, help="vLLM chooses if left out")
    other.add_argument("--max-model-len", type=int, default=16_384)
    other.add_argument("--label", default="stock", help="say here if vLLM was patched")
    args = parser.parse_args()

    run, settings = (serve_flux if args.engine == "flux" else serve_vllm)(args)
    summary = summarize(run, TARGET)
    for key, value in summary.items():
        print(f"{key:26}{value:12.4g}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "engine": args.engine,
                "model": args.model,
                "workload": args.workload,
                "seed": args.seed,
                "kv_gb": args.kv_gb,
                "settings": settings,
                "environment": environment(args.device),
                "target": asdict(TARGET),
                "summary": summary,
                "requests": [
                    {
                        "id": r.id,
                        "arrival": r.arrival,
                        "prompt_tokens": len(r.prompt),
                        "cached_tokens": r.cached_tokens,
                        "preemptions": r.preemptions,
                        "token_times": [round(t, 5) for t in r.token_times],
                    }
                    for r in run.requests
                ],
                "steps": [asdict(s) for s in run.steps],
            }
        )
    )


if __name__ == "__main__":
    main()
