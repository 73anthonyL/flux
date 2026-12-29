"""Serve a workload in real time on flux or vLLM and record every token's arrival.

Both engines run in this process, with no HTTP in between, get the same requests at the same
times, use greedy sampling, and are scored by the same code. vLLM keeps its own batching
defaults; only the KV memory is matched.

    python bench/serve.py flux --model DIR --workload chat-heavy --out results/run.json
    python bench/serve.py vllm --model DIR --workload chat-heavy --out results/run.json

A recorded trace is replayed at each of the given rates in turn, with one file per rate:

    python bench/serve.py flux --model DIR --workload azure-chat --rates 1 2 --out run.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from common import environment, load
from workloads import TARGET, TRACE_REQUESTS, TRACES, WORKLOADS, make

from flux.config import ModelConfig
from flux.engine import Engine, Run
from flux.executor import TorchExecutor
from flux.graphs import CudaRecorder
from flux.kv_cache import KVCache
from flux.metrics import summarize
from flux.paged_attention import GatherAttention
from flux.passes import Separate
from flux.prompt_attention import CopyingAttention
from flux.scheduler import Policy, Request, SchedulerConfig

BLOCK = 16
Save = Callable[[float | None, Run, dict], None]


def serve_flux(args: argparse.Namespace, save: Save) -> None:
    model = load(args.model, args.device, getattr(torch, args.dtype))
    if args.separate:
        model.passes, model.prompt_attention = Separate(), CopyingAttention()
    blocks = TorchExecutor.blocks_that_fit(model.config, BLOCK, int(args.kv_gb * 1e9), 2)
    settings = SchedulerConfig(
        max_running=args.max_running,
        max_step_tokens=args.step_tokens,
        policy=Policy(args.policy),
        overlap=args.overlap,
        first_token_target=args.first_token_target,
    )
    attention = GatherAttention(BLOCK) if args.attention == "gather" else None
    recorder = CudaRecorder() if args.graphs else None
    executor = TorchExecutor(model, blocks, BLOCK, attention, recorder)
    executor.record_all(args.max_running)

    recorded = asdict(settings) | {
        "blocks": blocks,
        "block_size": BLOCK,
        "prefix_cache": not args.no_prefix_cache,
        "graphs": args.graphs,
        "decode_attention": type(executor.decode_attention).__name__,
        "passes": type(model.passes).__name__,
        "prompt_attention": type(model.prompt_attention).__name__,
    }

    def run(workload: str, seed: int, rate: float | None = None) -> Run:
        requests, on_finish = make(workload, model.config.vocab_size, seed, rate, args.requests)
        cache = KVCache(blocks, BLOCK, not args.no_prefix_cache)
        executor.restart_clock()
        return Engine(executor, cache, settings).run(requests, on_finish)

    run("smoke", seed=10_000)  # warm up kernels and the memory allocator
    for rate in args.rates:
        save(rate, run(args.workload, args.seed, rate), recorded)


def serve_vllm(args: argparse.Namespace, save: Save) -> None:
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

    recorded = options | {"vllm": vllm.__version__, "label": args.label}

    async def run() -> None:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=args.model, **options))

        async def play(workload: str, seed: int, rate: float | None = None) -> Run:
            requests, on_finish = make(workload, vocab, seed, rate, args.requests)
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
            for rate in args.rates:
                save(rate, await play(args.workload, args.seed, rate), recorded)
        finally:
            engine.shutdown()

    asyncio.run(run())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["flux", "vllm"])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--workload", choices=[*WORKLOADS, *TRACES], default="smoke")
    parser.add_argument("--rates", type=float, nargs="+", help="requests per second, for a trace")
    parser.add_argument("--requests", type=int, default=TRACE_REQUESTS, help="for a trace")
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
    flux.add_argument("--max-running", type=int, default=SchedulerConfig.max_running)
    flux.add_argument("--overlap", action="store_true")
    flux.add_argument("--graphs", action="store_true", help="record decode steps, see graphs.py")
    flux.add_argument(
        "--separate", action="store_true", help="only kernels of PyTorch around decode attention"
    )
    flux.add_argument("--first-token-target", type=float, help="see SchedulerConfig")
    other = parser.add_argument_group("vllm only")
    other.add_argument("--attention-backend")
    other.add_argument("--vllm-step-tokens", type=int, help="vLLM chooses if left out")
    other.add_argument("--max-model-len", type=int, default=16_384)
    other.add_argument("--label", default="stock", help="say here if vLLM was patched")
    args = parser.parse_args()
    if (args.workload in TRACES) != bool(args.rates):
        parser.error("--rates goes with a trace, and a trace needs it")
    args.rates = args.rates or [None]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(rate: float | None, run: Run, settings: dict) -> None:
        summary = summarize(run, TARGET)
        print(f"\n{args.engine}, {args.workload}" + (f" at {rate} per second" if rate else ""))
        for key, value in summary.items():
            print(f"{key:26}{value:12.4g}", flush=True)
        out = args.out.with_stem(f"{args.out.stem}_at_{rate:g}") if rate else args.out
        out.write_text(
            json.dumps(
                {
                    "engine": args.engine,
                    "model": args.model,
                    "workload": args.workload,
                    "seed": args.seed,
                    "rate": rate,
                    "count": len(run.requests),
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

    (serve_flux if args.engine == "flux" else serve_vllm)(args, save)


if __name__ == "__main__":
    main()
