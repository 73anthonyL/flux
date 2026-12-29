"""What the GPU does in a step of flux and in the same step of vLLM, side by side.

    python bench/trace_steps.py flux --model DIR --out results/t4_trace_flux.json
    python bench/trace_steps.py vllm --model DIR --out results/t4_trace_vllm.json

Both engines get the same requests, and both are moved on step by step from here. Some steps are
timed as they are. The ones after them are recorded by PyTorch's profiler, which slows the launching
down but not the work on the GPU. Its kernels are sorted by name: matrix products, attention, and
what lies between them. All names are kept, so the sorting can be checked.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from common import environment, load
from torch.profiler import ProfilerActivity, profile

BLOCK = 16
STEP_TOKENS = 512
SCENES = {  # requests that write, their prompt, and whether prompts fill up every step
    "1 request": (1, 256, False),
    "8 requests": (8, 1024, False),
    "64 requests": (64, 256, False),
    "8 requests and prompts": (8, 1024, True),
    "64 requests and prompts": (64, 256, True),
}
LONG = 2048  # tokens of the prompts that fill up the steps
KINDS = {
    "products": r"gemm|gemv|cublas|matmul",
    "attention": r"scan_history|merge_splits|attention|prefill|decode|pagedkv|flashinfer|softmax",
}


class Flux:
    def __init__(self, args: argparse.Namespace) -> None:
        from flux.engine import Engine
        from flux.executor import TorchExecutor
        from flux.graphs import CudaRecorder
        from flux.kv_cache import KVCache
        from flux.passes import Separate
        from flux.prompt_attention import CopyingAttention
        from flux.scheduler import SchedulerConfig

        model = load(args.model, "cuda", torch.float16)
        if args.separate:
            model.passes, model.prompt_attention = Separate(), CopyingAttention()
        blocks = TorchExecutor.blocks_that_fit(model.config, BLOCK, int(args.kv_gb * 1e9), 2)
        record = CudaRecorder() if args.graphs else None
        executor = TorchExecutor(model, blocks, BLOCK, record=record)
        executor.record_all(64)
        self.vocab = model.config.vocab_size
        config = SchedulerConfig(max_step_tokens=STEP_TOKENS, overlap=args.overlap)
        self.new = lambda: Engine(executor, KVCache(blocks, BLOCK, prefix_caching=False), config)
        self.settings = {
            "passes": type(model.passes).__name__,
            "prompt_attention": type(model.prompt_attention).__name__,
            "graphs": args.graphs,
            "overlap": args.overlap,
        }

    def start(self) -> None:
        self.engine, self.requests = self.new(), {}

    def add(self, name: int, prompt: list[int], new_tokens: int) -> None:
        from flux.scheduler import Request

        self.requests[name] = Request(name, prompt, new_tokens)
        self.engine.scheduler.add(self.requests[name])

    def step(self) -> None:
        self.engine.step()

    def written(self, name: int) -> int:
        return len(self.requests[name].token_times)

    def stop(self) -> None:
        while self.engine.has_work:
            self.engine.step()


class Vllm:
    def __init__(self, args: argparse.Namespace) -> None:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # or its steps cannot be made from here
        import vllm

        from flux.config import ModelConfig

        options = {"compilation_config": {"cudagraph_mode": "NONE"}} if args.no_graphs else {}
        llm = vllm.LLM(
            args.model,
            dtype="half",
            kv_cache_memory_bytes=int(args.kv_gb * 1e9),
            enable_prefix_caching=False,
            max_model_len=8192,
            max_num_batched_tokens=STEP_TOKENS,
            generation_config="vllm",
            **options,
        )
        self.engine, self.sampling = llm.llm_engine, vllm.SamplingParams
        self.vocab = ModelConfig.from_hf(args.model).vocab_size
        self.settings = {"vllm": vllm.__version__, "graphs": not args.no_graphs}
        self.scene = 0

    def start(self) -> None:
        self.scene += 1
        self.tokens: dict[str, int] = defaultdict(int)

    def add(self, name: int, prompt: list[int], new_tokens: int) -> None:
        sampling = self.sampling(
            temperature=0.0, max_tokens=new_tokens, ignore_eos=True, detokenize=False
        )
        self.engine.add_request(f"{self.scene}-{name}", {"prompt_token_ids": prompt}, sampling)

    def step(self) -> None:
        for output in self.engine.step():
            self.tokens[output.request_id] = len(output.outputs[0].token_ids)

    def written(self, name: int) -> int:
        return self.tokens[f"{self.scene}-{name}"]

    def stop(self) -> None:
        while self.engine.has_unfinished_requests():
            self.engine.step()


def kind(name: str) -> str:
    return next((k for k, names in KINDS.items() if re.search(names, name, re.I)), "between")


def sort_out(events: list[dict], steps: int) -> dict:
    """Per step: time and number of kernels of each kind, and how long the GPU had nothing to do."""
    work = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not work:
        return {}
    names: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    kinds: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    end, idle = min(e["ts"] for e in work), 0.0
    for e in sorted(work, key=lambda e: e["ts"]):
        short = e["name"][:160]
        for totals in (names[short], kinds[kind(e["name"])]):
            totals[0] += 1 / steps
            totals[1] += e["dur"] / 1e3 / steps
        idle += max(0.0, e["ts"] - end) / 1e3 / steps
        end = max(end, e["ts"] + e["dur"])
    first = min(e["ts"] for e in work)

    def table(totals: dict[str, list[float]]) -> dict:
        ordered = sorted(totals.items(), key=lambda item: -item[1][1])
        return {name: {"launches": n, "ms": ms} for name, (n, ms) in ordered}

    span = (end - first) / 1e3 / steps
    return {"kinds": table(kinds), "idle_ms": idle, "span_ms": span, "names": table(names)}


def measure(engine: Flux | Vllm, writing: int, length: int, prompts: bool, steps: int) -> dict:
    rng = np.random.default_rng(0)

    def prompt(tokens: int) -> list[int]:
        return rng.integers(0, engine.vocab, tokens).tolist()

    engine.start()
    room = STEP_TOKENS - writing
    count = -(-(3 * steps + 8) * room // LONG) + 1 if prompts else 0
    for i in range(writing):
        engine.add(i, prompt(length), 4 * steps + 40 + writing * length // STEP_TOKENS)
    while min(engine.written(i) for i in range(writing)) < 3:
        engine.step()
    for i in range(count):
        engine.add(writing + i, prompt(LONG), 1)
    for _ in range(4):  # the first of them may still be steps without a prompt
        engine.step()

    def timed() -> float:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            engine.step()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - start) / steps

    before = engine.written(0)
    undisturbed = timed()
    tokens = engine.written(0) - before
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recorded:
        slowed = timed()
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "trace.json"
        recorded.export_chrome_trace(str(file))
        parts = sort_out(json.loads(file.read_text())["traceEvents"], steps)
    engine.stop()
    row = {"writing": writing, "history": length, "prompts": prompts, "steps": steps}
    return row | {"tokens": tokens, "step_ms": undisturbed, "traced_step_ms": slowed, **parts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("engine", choices=["flux", "vllm"])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--kv-gb", type=float, default=4.0)
    parser.add_argument(
        "--separate", action="store_true", help="flux before passes.cu and prompt_attention.cu"
    )
    parser.add_argument("--graphs", action="store_true", help="flux with recorded decode steps")
    parser.add_argument("--overlap", action="store_true", help="flux with overlapped steps")
    parser.add_argument("--no-graphs", action="store_true", help="vLLM without CUDA graphs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = (Flux if args.engine == "flux" else Vllm)(args)
    rows: dict[str, list[dict]] = {name: [] for name in SCENES}
    for i in range(args.rounds + 1):
        for name, scene in SCENES.items():
            row = measure(engine, *scene, args.steps)
            if i:  # the first round is a warm-up
                rows[name].append(row)
    for name, runs in rows.items():
        middle = sorted(runs, key=lambda r: r["step_ms"])[len(runs) // 2]
        print(f"{name}: {middle['step_ms']:.2f} ms, idle {middle.get('idle_ms', 0):.2f}")
        for k, part in middle.get("kinds", {}).items():
            print(f"   {k:10} {part['ms']:7.2f} ms in {part['launches']:6.1f} launches", flush=True)
    args.out.parent.mkdir(exist_ok=True)
    result = {"engine": args.engine, "settings": engine.settings, "scenes": rows}
    args.out.write_text(json.dumps(result | {"environment": environment("cuda")}, indent=1))


if __name__ == "__main__":
    main()
