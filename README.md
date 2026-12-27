# flux

[![tests](https://github.com/73anthonyL/flux/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/73anthonyL/flux/actions/workflows/test.yml)

A small LLM inference engine for Qwen2.5, built to be measured and explained. It has a GPU
kernel that attends over paged KV memory in place, prefix caching, continuous batching with
chunked prefill and preemption, and a cost model that lets the real scheduler run on a
simulated GPU.

**Status:** runs on CPU, Apple M1 and NVIDIA T4. The techniques are established ones; see
[prior art](docs/planning/PRIOR_ART.md) for who did them first.

## Results on a Tesla T4

Qwen2.5-1.5B-Instruct in float16 on one Kaggle T4. The shared-prompt chat workload is 300
requests arriving at 3 per second, each starting with the same 1024 tokens. Every row is the
same engine with one thing changed:

| | Median gap between tokens | 99th percentile gap | Median time to first token |
|---|---|---|---|
| flux | 34 ms | 126 ms | 0.11 s |
| Copying attention instead of the kernel | 56 ms | 187 ms | 0.16 s |
| Whole prompts first, up to 2048 tokens per step | 35 ms | 282 ms | 0.09 s |
| No prefix cache | 125 ms | 149 ms | 2.5 s |
| Static batching | 37 ms | 48 ms | 10.7 s |

- **Offline, against Hugging Face's continuous batching:** 1096 against 357 tokens/s for 64
  prompts of random tokens, with 61 of 64 outputs identical. The other 3 are not explained yet;
  the next run checks how close each choice was.
- **Against vLLM:** no fair result yet. Released vLLM 0.36.0 falls back to a slow attention path
  on this GPU ([issue #60821](https://github.com/vllm-project/vllm/issues/60821)), so beating it
  would prove nothing. A run with the unmerged fix is in progress.

### A weakness these runs exposed, and the fix

The table above was measured with a kernel that gave each request one thread block per KV head.
A single request then used 2 of the GPU's 40 processors, and every step waited for the longest
history in the batch. Long histories are now split between thread blocks, whose partial softmax
results are merged by the same online rule. Each warp also starts several memory loads before it
waits for the first. Within one sweep, splitting took 1 x 2048 from 203 to 39 us, and the extra
loads added nothing there. They help where there is little to split: 1 x 256 went from 45 to
38 us and 64 x 1024 from 249 to 230 us. One layer of attention on the T4:

| Requests x longest history | Copying | Before the fix | After |
|---|---|---|---|
| 1 x 2048 | 311 us | 443 us | 52 us |
| 4 x 2048 | 393 us | 379 us | 86 us |
| 16 x 2048 | 618 us | 261 us | 179 us |
| 64 x 1024 | 894 us | 269 us | 219 us |

"Before" comes from an earlier run than the other two columns. The kernel is now 3.0 to 6.0
times faster than copying on all 11 shapes measured, and a whole decode step is 1.20 to 1.57
times faster. [`tune_cuda.py`](bench/tune_cuda.py) then compared 30 settings; the best is now
the default and averages about 5% faster than the one in this table. The serving table has not
been measured again yet.

Raw numbers are in [`results/t4_run1`](results/t4_run1) and
[`results/t4_tuning`](results/t4_tuning).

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

## Guessing ahead

`--draft-tokens 8` turns on speculative decoding without a second model, also known as prompt
lookup. When the last three tokens have occurred before in the request, the tokens that followed
them are guessed to follow again, and the next step checks all the guesses at once
([`speculation.py`](src/flux/speculation.py)).

Reading blocks in place makes this simple. The kernel already gives every row of the batch its own
history length, so a guess is one more row on the same blocks, and its length hides the guesses
after it. On a T4 a step with 16 rows took 3% longer than a step with one.

A guess is kept only if it is the token that would have been chosen anyway. This also holds for
sampled output, because a request's random numbers depend only on its seed and the position. The
tests compare outputs with and without guessing, under preemption, sampling and stop tokens. The
speed on real text ([`speculate.py`](bench/speculate.py)) has not been measured on a T4 yet.

## Predictions for the T4, against what happened

These were committed before any T4 run, from guessed hardware constants (`T4_GUESS`). One decode
step with the kernel:

| Requests x history | Predicted | Measured |
|---|---|---|
| 1 x 1024 | 18 ms | 20 ms |
| 16 x 1024 | 20 ms | 23 ms |
| 64 x 512 | 22 ms | 30 ms |

All three were too optimistic, the largest batch by the most.

`bench/make_notebook.py` packs the project into the Kaggle notebook that produced them.

## Does the cost model work?

Partly. It predicts isolated steps well and served traffic less well.

**On the T4**, with constants fitted on that GPU, the median error was 9.8% on unseen step shapes
(3.3% for the three-parameter line) and 7 to 35% on served steps, where it was too fast overall
on every workload. The model charges for the total history, but the time followed the longest
one: a line through the number of requests and the longest history predicts decode steps of an
unseen workload to 2.5 to 5.3%, against 7 to 27% with the total (`bench/explain_steps.py`). That
fits the kernel weakness above.

**On the M1:**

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
| `src/flux/speculation.py` | Guesses the next tokens from repeated text |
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
