# T4 baseline facts: vLLM on a Kaggle T4

Checked 2026-12-26 from docs and source. Nothing was run. "Derived" means our arithmetic or inference.

## Main risk

**Stock vLLM 0.36.0 runs on T4, but with a slow attention backend.** Beating it alone would be an unfair result.

- FlashAttention needs compute capability 8.0+ ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/attention/backends/flash_attn.py#L615)). FlashInfer is gated to 8.0+ since v0.24.0 ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/attention/backends/flashinfer.py#L879)). T4 falls back to Triton, and explicitly requesting FlashInfer raises an error ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/platforms/cuda.py#L462)).
- Triton 3.3+ does not use tensor cores below 8.0 ([#60821](https://github.com/vllm-project/vllm/issues/60821), open).
- A contributor's T4 numbers for our exact model, batch 1, Triton vs FlashInfer: 2,048-token prefill 0.807 s vs 0.258 s; 8,000-token prefill 10.154 s vs 1.134 s ([PR #55380](https://github.com/vllm-project/vllm/pull/55380#issuecomment-6078243951)).

**Recommended baselines**

1. Primary: 0.36.0 plus the unmerged [PR #55380](https://github.com/vllm-project/vllm/pull/55380) change to `flashinfer.py` (Python only). Disclose the patch. FlashInfer then JIT-compiles on T4 and needs `nvcc`, so exclude first-run compilation.
2. Secondary: stock 0.36.0, labelled "Triton fallback".
3. Stock alternative: 0.21.0, which still [allows 7.5](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/attention/backends/flashinfer.py). FlashInfer on T4 for our model there: not verified.

Avoid 0.23.0: its pinned FlashInfer 0.6.12 [failed on T4](https://github.com/flashinfer-ai/flashinfer/issues/3620) with fp16 and head size 128, which is our head size. A user also reported a [0.22 crash on T4 that 0.21 did not have](https://github.com/vllm-project/vllm/issues/45293) (cause undiagnosed).

Confirm the backend from the startup log on every run.

## 1. T4 hardware

| Fact | Value |
|---|---|
| Architecture | Turing, 2,560 CUDA cores, 320 tensor cores ([datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf)) |
| Memory | 16 GB GDDR6 (datasheet) |
| Bandwidth | "Up to 320 GB/s" ([product brief, 2020](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf)); the 2019 datasheet says 300 |
| FP32 / FP16 | 8.1 TFLOPS / 65 TFLOPS mixed precision (datasheet). FP16 without tensor cores: not verified |
| Compute capability | 7.5 ([NVIDIA](https://developer.nvidia.com/cuda-gpus)) |
| bf16 | Not supported ([vLLM source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/platforms/cuda.py#L304)) |
| ECC | On by default, configurable (product brief). Where ECC affects memory, the total drops "several percent" ([nvidia-smi docs](https://docs.nvidia.com/deploy/nvidia-smi/index.html)). Kaggle's usable amount: not verified |

## 2. vLLM release

- Latest: **0.36.0**, 2026-12-25. Needs Python 3.11–3.14 and torch 2.14.0 ([PyPI](https://pypi.org/project/vllm/0.36.0/)).
- T4 is still listed as supported ([docs](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/getting_started/installation/gpu.cuda.inc.md)), and x86 wheels are built for 7.5 ([pipeline](https://github.com/vllm-project/vllm/blob/v0.36.0/.buildkite/release-pipeline.yaml#L10)). No T4 report on 0.36.0 itself was found.
- Built for CUDA 13, which needs driver 580+ ([NVIDIA](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)). 0.32.0 is the last release with CUDA 12.9 wheels (same vLLM docs).
- Install in a fresh environment, as the docs advise: `uv pip install vllm==0.36.0 --torch-backend=auto`.
- `--dtype half`: `auto` already falls back from bf16 to fp16 on T4 with a warning ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/model.py#L2733)). Set it explicitly anyway.
- CUDA graphs: no T4-specific capture bug found in an issue search. This is not proof.

## 3. Fairness settings (0.36.0, T4)

| Setting | Default |
|---|---|
| Prefix caching | On ([cache.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py#L289)) |
| Block size | 64 tokens; 16 in 0.21.0 (cache.py) |
| `gpu_memory_utilization` | Unset: 1.0 with the extensible KV cache (default on CUDA), otherwise 0.92 (cache.py) |
| `max_num_seqs` | 256 ([arg_utils.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py#L3111)) |
| `max_num_batched_tokens` | 2,048 for `serve`, 8,192 for offline `LLM` (arg_utils.py) |
| Chunked prefill | On ([scheduler.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py)) |
| Policy | `fcfs` (scheduler.py) |
| Async scheduling | On for generation ([vllm.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/vllm.py#L1988)) |
| `enforce_eager` | False: CUDA graphs and `torch.compile` on ([model.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/model.py#L309)) |

- Give both engines the same KV budget with `kv_cache_memory_bytes`, which overrides `gpu_memory_utilization` (cache.py).
- **Sampling trap:** the server loads the model's `generation_config.json` by default (model.py). For this model that sets [repetition penalty 1.1, temperature 0.7, top-k 20](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/generation_config.json). Use `--generation-config vllm` and `--temperature 0`.

**Running it** ([CLI docs](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/benchmarking/cli.md), [serve.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py))

`vllm bench serve --backend vllm --endpoint /v1/completions --dataset-name custom --dataset-path data.jsonl --skip-chat-template --custom-output-len -1 --disable-shuffle --ignore-eos --temperature 0 --request-rate 2`

- Each JSONL row has `prompt` and optional `output_tokens`, used only with `--custom-output-len -1`; the default is 256 ([datasets.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/datasets/datasets.py#L1670)).
- A finite rate gives Poisson arrivals; the default is `inf`.
- `vllm bench throughput` **does not accept `custom`** and prints only requests/s and tokens/s ([source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/throughput.py#L797)). Use `bench serve` at rate `inf` instead.
- Default report: mean, median and P99 of TTFT, TPOT and ITL. Request `e2el` through `--percentile-metrics`.

Client-side definitions ([request code](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/lib/endpoint_request_func.py#L253), [serve.py](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py#L680)):

- **TTFT:** just before the HTTP POST to the first streamed chunk with `choices`.
- **TPOT:** (latency − TTFT) / (output tokens − 1), per request.
- **ITL:** gap between consecutive chunks, pooled over requests. A chunk may hold several tokens.

Derived: serve our engine through the same streaming endpoint and measure both with this client.

## 4. Kaggle

- GPU quota: 30 h/week, "sometimes higher" ([docs](https://www.kaggle.com/docs/efficient-gpu-usage)).
- 12 h per GPU session; T4 option is **2 GPUs**, 4 CPU cores, 29 GB RAM; 20 GB saved disk ([docs](https://www.kaggle.com/docs/notebooks)). Pin one GPU. Whether two GPUs use quota faster: not verified.
- Idle timeout: the two pages disagree (20 vs 60 min). Use "Save & Run All" for long runs.
- Image v173 (2026-10-30): Python 3.13, torch 2.11.0+cu130, CUDA 13.0 `nvcc`, Nsight Compute 2025.3.1 ([release](https://github.com/Kaggle/docker-python/releases/tag/v173-GPU-83f7b285b2fc8e20265817fc233825a31a385718fc4aa75e65caa900d968a378)). Images change about every two weeks. Host driver: not verified.
- `pip` needs Internet enabled in settings (docs). Phone verification requirement: forum posts only, not verified.
- Model: Input > Add Input > [qwen-lm/qwen2.5](https://www.kaggle.com/models/qwen-lm/qwen2.5), Transformers, `1.5b-instruct`.

Profilers (none verified on Kaggle):

- **Nsight Compute:** in a container, needs host-side access or `--cap-add=SYS_ADMIN` ([NVIDIA](https://developer.nvidia.com/ERR_NVGPUCTRPERM)). Probably blocked.
- **torch.profiler:** uses CUPTI through [Kineto](https://github.com/pytorch/kineto/blob/main/libkineto/README.md). NVIDIA says tracing works for non-admins [since CUDA 10.2](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-cupti). Most likely to work.
- **Nsight Systems:** CPU sampling needs `SYS_ADMIN`, privileged mode or a seccomp profile ([guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)). CUDA trace alone: not verified.

## 5. Qwen2.5-1.5B-Instruct

From [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json):

| Layers | Hidden | Heads | KV heads | Intermediate | Vocab | rope_theta | Tied embeddings | Stored dtype |
|---|---|---|---|---|---|---|---|---|
| 28 | 1,536 | 12 | 2 | 8,960 | 151,936 | 1,000,000 | Yes | bf16 |

- Parameters: 1,543,714,304 ([HF API](https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct)).
- Derived: head size 128; fp16 weights about 3.09 GB; fp16 KV cache 28,672 bytes per token.
