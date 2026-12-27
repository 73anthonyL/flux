# flux

A small LLM inference engine for Qwen2.5, built to be measured and explained. It has a GPU
kernel that attends over paged KV memory in place, prefix caching, continuous batching with
chunked prefill and preemption, and a cost model that lets the real scheduler run on a
simulated GPU.

**Status:** works on CPU and on an Apple M1. **It has not run on an NVIDIA GPU yet**, so there
are no T4 results, only predictions. The techniques are established ones; see
[prior art](docs/planning/PRIOR_ART.md) for who did them first.

## The kernel

KV memory is split into 16-token blocks, so a request's history is scattered. The simple way to
attend over it is to copy the blocks into one contiguous buffer, padded to the longest request,
and call PyTorch's attention. That passes over the history three times. The kernel follows the
block table and reads each request's own history once.

It gets away with one pass by computing the softmax online: it keeps the largest score so far
and rescales its running sums when a larger one appears. The header of
[`paged_attention.metal`](src/flux/paged_attention.metal) explains how the work is divided.
[`paged_attention.cu`](src/flux/paged_attention.cu) is the same algorithm in CUDA.

Measured on an M1 with random weights in a small model (12 layers, 4 query heads per KV head, 64
channels each):

| Requests x longest history | Attention, copying | Attention, in place | | Whole step |
|---|---|---|---|---|
| 1 x 1024 | 0.66 ms | 0.15 ms | 4x | 1.3x faster |
| 4 x 2048 | 2.50 ms | 0.20 ms | 13x | 2.5x faster |
| 16 x 1024 | 5.19 ms | 0.32 ms | 16x | 3.5x faster |
| 64 x 256 | 5.24 ms | 0.21 ms | 25x | 3.0x faster |

The kernel reaches at most about 60% of the M1's 68 GB/s, so it is not at the memory limit.

## Against Hugging Face, on the M1

32 prompts, 32 new tokens each, the same weights in both engines
([`compare_hf.py`](bench/compare_hf.py)). flux produced 327 tokens/s and Hugging Face's
continuous batching 191, and **all 32 outputs were identical**. Treat the ratio loosely: this is
a small random model on a laptop GPU that Hugging Face's engine is not tuned for.

## Serve a model

```bash
pip install -e ".[server]"
python -m flux.server --model /path/to/Qwen2.5-1.5B-Instruct
curl http://127.0.0.1:8000/v1/chat/completions -d '{"stream": true,
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

The API follows OpenAI's chat and text completions, with streaming, `temperature`, `top_p` and
`seed`. Clients that arrive while others are running join the next step, and a client that
disconnects gives its memory back. A seeded output does not depend on who else is being served.
It listens on this machine only by default and has no authentication. Tested so far with a tiny
model and the real tokenizer, not yet with the full 1.5B weights.

## Predictions for the T4, written before running on one

Time for one decode step of Qwen2.5-1.5B, from guessed hardware constants (`T4_GUESS`):

| Requests x history | Copying | In place |
|---|---|---|
| 1 x 1024 | 18 ms | 18 ms |
| 16 x 1024 | 24 ms | 20 ms |
| 64 x 512 | 30 ms | 22 ms |
| 64 x 2048 | 68 ms | 35 ms |

`bench/make_notebook.py` packs the project into a Kaggle notebook that tests these and also runs
vLLM, as released and with the change from
[PR #55380](https://github.com/vllm-project/vllm/pull/55380) that restores its faster T4 path.

## Does the cost model work?

Partly. On the M1:

- **Unseen step shapes:** median error 9.5%. A three-parameter line that knows nothing about
  hardware does slightly better, at 7.3%.
- **Three recorded serving runs:** median step error 12 to 13%. Total busy time was off by +3%,
  +3% and -13%.
- **Time to first token:** 37 to 48% too optimistic every time, and that has a cause.

Calibration repeats each shape on a warm GPU. Real prompts nearly all have different lengths,
and often arrive when the GPU is idle. [`first_use.py`](bench/first_use.py) times the same kind
of prompt step in each situation:

| | Length seen before | New length |
|---|---|---|
| GPU busy | 41 ms | 48 ms |
| GPU idle for 0.25 s | 52 ms | 59 ms |

The model leaves out both effects. They may be much smaller on a T4, which the notebook checks.

## Layout

| File | What it does |
|---|---|
| `src/flux/paged_attention.*` | Decode attention: the Metal and CUDA kernels, and the copying version |
| `src/flux/kv_cache.py` | Which block holds which tokens, sharing, eviction |
| `src/flux/scheduler.py` | Who runs in each step, and for how many tokens |
| `src/flux/model.py` | Qwen2 forward pass over a mixed batch of decodes and prompt chunks |
| `src/flux/executor.py` | Runs a step on a real model or on a virtual clock |
| `src/flux/cost_model.py` | Predicts step time; includes a simpler rival model |
| `src/flux/engine.py` | The serving loop |
| `src/flux/server.py` | OpenAI-compatible HTTP server with streaming |
| `bench/` | Every number above, plus serving runs and a simulated ablation |

## Run

```bash
pip install -e ".[dev]"
python -m pytest                                  # FLUX_TEST_MODEL=<snapshot dir> adds real weights
python bench/attention.py --device mps --bandwidth 68e9 --max-entries 32768 --out results/m1_attention.json
python bench/compare_hf.py --device mps --out results/m1_vs_hf.json
python bench/ablation_sim.py                      # no GPU needed, results are simulated
python bench/make_notebook.py                     # writes kaggle/flux_t4.ipynb for the T4 run
```

## What the tests check

- Logits match Hugging Face's Qwen2 for any way of cutting the prompt into chunks.
- Batching, sharing, chunking and preemption never change a request's output tokens, and neither
  does the kernel.
- Both kernels match a float32 reference on histories of awkward lengths. Without an NVIDIA GPU,
  the CUDA source runs on CPU threads under a small emulator and is compiled for the T4's
  architecture. That checks its logic. It does not check its speed or how it is launched.
- Forty simultaneous HTTP clients get the same text as each would alone.
- Under random load, no block leaks, no two requests write the same slot, and nothing writes to
  a shared block.

## Limits

- Qwen2 architecture, one GPU. The server has no tools, stop strings or log probabilities.
- The kernels need float16 and heads whose width is a multiple of 32. Anything else copies.
- Prompt chunks still copy their blocks. Hundreds of queries share that copy, so it matters less.
