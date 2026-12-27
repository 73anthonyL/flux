# flux

A small LLM inference engine for Qwen2.5, built to be measured and explained. It has paged
KV-cache memory with prefix caching, continuous batching with chunked prefill and preemption,
and a cost model that lets the real scheduler run on a simulated GPU.

**Status:** works and is tested on CPU and an Apple M1. **It has not run on a T4 yet, so there
are no performance results.** The techniques are established ones; see
[prior art](docs/planning/PRIOR_ART.md) for who did them first.

## Layout

| File | What it does |
|---|---|
| `src/flux/kv_cache.py` | Which block holds which tokens, sharing, eviction |
| `src/flux/scheduler.py` | Who runs in each step, and for how many tokens |
| `src/flux/model.py` | Qwen2 forward pass over a mixed batch of decodes and prompt chunks |
| `src/flux/executor.py` | Runs a step on a real model or on a virtual clock |
| `src/flux/cost_model.py` | Predicts step time; includes a simpler rival model |
| `src/flux/engine.py` | The serving loop |
| `bench/` | Calibration, attention microbenchmark, serving comparison with vLLM, simulated ablation |

## Run

```bash
python -m pytest                                  # FLUX_TEST_MODEL=<snapshot dir> adds real weights
export PYTHONPATH=src
python bench/ablation_sim.py                      # no GPU needed, results are simulated
python bench/calibrate.py --device mps --max-context 1024 --max-tokens 16384 --out results/m1.json
python bench/make_notebook.py                     # writes kaggle/flux_t4.ipynb for the T4 run
```

## What the tests check

- Logits match Hugging Face's Qwen2 for any way of cutting the prompt into chunks.
- Batching, sharing, chunking and preemption never change a request's output tokens.
- Under random load, no block leaks, no two requests write the same slot, and nothing writes to
  a shared block.

## Limits

- Greedy sampling, Qwen2 architecture, one GPU, no HTTP server.
- Attention copies each request's blocks into a contiguous buffer first. That copy is the
  largest known inefficiency.
