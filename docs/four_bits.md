[flux](../README.md)

# Weights in 4 bits

With few users, a GPU spends most of a decode step reading the weights once. In 4 bits there is
less to read. Every 32 weights in a row share a scale and an offset, 5 bits per weight in all
([`quantized.py`](../src/flux/quantized.py)).

```bash
python -m flux.gptq --model DIR --text FILE --out ROUNDED_DIR   # once
python -m flux.server --model ROUNDED_DIR --graphs              # --graphs on NVIDIA GPUs only
```

**The kernels multiply with the 4-bit numbers directly**, in Metal and in CUDA
([`quantized.metal`](../src/flux/quantized.metal), [`quantized.cu`](../src/flux/quantized.cu)). Up
to 4 tokens on an M1, or 8 with CUDA, share what is read. That helps small batches only: every token
needs its own arithmetic, and unpacking comes on top. When a step has many tokens, as with a prompt,
the matrix is restored to float16 for the moment and the ordinary product does the rest.

Decode steps of Qwen2.5-0.5B-Instruct on an M1 ([`fourbit.py`](../bench/fourbit.py)):

| Requests | float16, 0.99 GB | 4 bits, 0.31 GB | |
|---|---|---|---|
| 1 | 31 ms | 18 ms | 1.8x |
| 2 | 32 ms | 24 ms | 1.3x |
| 4 | 33 ms | 30 ms | 1.1x |
| 8 | 40 ms | 52 ms | 0.8x |
| 16 | 60 ms | 89 ms | 0.7x |

So it is for one or a few users, or for a model that would not fit otherwise. From 8 requests on it
was slower here. The gain is also smaller than the 3.0x of a single product with one token, because
attention, sampling and launching the work take as long as before.

**On a T4 it needs `--graphs`.** Decode steps of Qwen2.5-1.5B-Instruct, all on the same machine
([`launching.py`](../bench/launching.py), numbers for [float16](../results/t4_run7/launching_float16.json)
and [4 bits](../results/t4_run7/launching_gptq.json)):

| Requests x prompt | float16, 3.09 GB | 4 bits, 0.97 GB | 4 bits with `--graphs` | Predicted | Against float16 |
|---|---|---|---|---|---|
| 1 x 256 | 16.9 ms | 17.4 ms | **7.5 ms** | 8.0 ms | 2.2x |
| 3 x 256 | 17.2 ms | 21.6 ms | 11.7 ms | 10.6 ms | 1.5x |
| 4 x 256 | 17.0 ms | 19.0 ms | 11.5 ms | 11.0 ms | 1.5x |
| 10 x 600 | 18.3 ms | 25.9 ms | 28.5 ms | 31.3 ms | 0.6x |
| 16 x 256 | 18.3 ms | 32.3 ms | 32.3 ms | 36.8 ms | 0.6x |
| 64 x 256 | 27.6 ms | 49.7 ms | 49.4 ms | 53.2 ms | 0.6x |

The first expectation was 1.9x for one user, without `--graphs`, and it was wrong. A single product
does get 2.7 times faster, but a [first run](../results/t4_run5/fourbit.json) gained 1.1x and this
one nothing. The CPU was the limit: it took 15.1 of 15.9 ms to launch a step, and 0.6 ms later the
GPU was done ([`step_parts.py`](../bench/step_parts.py),
[numbers](../results/t4_run7/step_parts_gptq.json)). `--graphs` launches a step
[with a single call](attention.md). It gains almost nothing in float16, where the GPU is the limit.
The prediction in the table was [written down](../results/t4_fourbit_recorded_prediction.json)
before the run.

From 10 requests on, the GPU is the limit in 4 bits too, and float16 is faster. With 10 requests
`--graphs` even costs 10%, because a recorded step has a fixed shape and this one is padded to 12.

**Which numbers to round to matters as much as how many bits there are.**
[`gptq.py`](../src/flux/gptq.py) implements [GPTQ](https://arxiv.org/abs/2210.17323). It runs
ordinary web text through the model, one layer in memory at a time, and rounds the columns of a
matrix one after the other. After each, the columns that are left are changed to make up for the
error. The measure is perplexity on WikiText-2's test split, where lower is better
([`quality.py`](../bench/quality.py)). The 0.5B model read its first 40,960 tokens, the 1.5B model
all 299,008:

| Qwen2.5-0.5B-Instruct | Perplexity | | Same likeliest token as float16 |
|---|---|---|---|
| float16 | 13.82 |  |  |
| 4 bits, each weight to the nearest number | 15.51 | +12.2% | 80% |
| 4 bits, GPTQ | 14.45 | +4.6% | 88% |

| Qwen2.5-1.5B-Instruct | Perplexity | | Same likeliest token as float16 |
|---|---|---|---|
| float16 | 9.65 |  |  |
| 4 bits, each weight to the nearest number | 10.57 | +9.5% | 83% |
| 4 bits, GPTQ | 9.96 | +3.2% | 91% |

On multiple-choice tests GPTQ costs up to two points: 63.6 instead of 65.5% on ARC-Easy, 29.8
instead of 30.7% on ARC-Challenge, 40.2 instead of 40.6% on HellaSwag ([accuracy](accuracy.md)).

**Tool calls suffer a little more.** The rounded 1.5B model did the tasks of the Berkeley
Function Calling Leaderboard with the [rules for its calls](schemas.md) switched on
([float16](../results/t4_run9/calls_float16.json), [4 bits](../results/t4_run9/calls_gptq.json)):

| Tasks done right | float16 | 4 bits, GPTQ |
|---|---|---|
| 2,311 that need a call | 74.1% | 71.0% |
| 1,124 that need none | 59.9% | 74.3% |

It calls less often. That is wrong in the first row and right in the second, so the sum of both,
69.5 against 72.1%, says little.

**A 7B model fits on one T4 this way**, in 4.76 GB. In float16 its weights alone take 15 GB, all that
the card has. Qwen2.5-7B-Instruct in 4 bits, next to the 1.5B model in float16:

| | 1.5B, float16 | 7B, 4 bits |
|---|---|---|
| Weights | 3.09 GB | 4.76 GB |
| Perplexity on the same text | 9.65 | 7.59 |
| Tool calls, 2,311 tasks that need one | 74.1% | 80.8% |
| Tool calls, 1,124 tasks that need none | 59.9% | 70.0% |
| Decode step, 1 request | 16.9 ms | 29.3 ms |
| Decode step, 8 requests | 17.7 ms | 79.6 ms |

So the larger model is better at everything and slower at everything
([steps](../results/t4_run10/fourbit_7b.json), [perplexity](../results/t4_run10/quality_7b.json),
[tool calls](../results/t4_run10/calls_7b.json)). What rounding costs the 7B model is not known, as it
cannot run here without. An [earlier run](../results/t4_run7/calls_7b.json), before the way around
[a bug in PyTorch](mask_bug.md), did 80.2% of the tasks that need a call.

**For the 7B model `--graphs` is not worth it**, except with 3 requests
([`launching.py`](../bench/launching.py), [numbers](../results/t4_run10/launching_7b.json)):

| Requests x prompt | 4 bits | 4 bits with `--graphs` | Predicted, without and with |
|---|---|---|---|
| 1 x 256 | 34.4 ms | 34.6 ms | 28.9 and 28.4 ms |
| 3 x 256 | 78.0 ms | 54.8 ms | |
| 4 x 256 | 55.0 ms | 54.8 ms | 53.3 and 52.8 ms |
| 10 x 600 | 123.9 ms | 138.0 ms | |
| 16 x 256 | 163.3 ms | 163.9 ms | |
| 64 x 256 | 201.8 ms | 199.0 ms | |

A step of this model takes the GPU longer than the CPU needs to launch it, so launching it faster saves
nothing. The [prediction](../results/t4_fourbit_7b_recorded_prediction.json) was 0.5 ms, less than the
rounds differ from each other. The gain with 3 requests comes from the padding. There are kernels for
8, 4, 2 and 1 tokens, so 3 requests read the weights twice, and 3 padded to 4 only once.

One request took 29.3 ms per step in `fourbit.py` and 34.4 ms in `launching.py` right after it, on the
same GPU. The reason is not known, as the clock of the GPU was not recorded.

The first attempt to round it filled the T4 after seven layers. A test then showed that every layer
stayed in memory until Python's garbage collector came by. Without that, it went through.
