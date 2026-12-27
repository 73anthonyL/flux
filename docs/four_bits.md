[flux](../README.md)

# Weights in 4 bits

With few users, a GPU spends most of a decode step reading the weights once. In 4 bits there is
less to read. Every 32 weights in a row share a scale and an offset, 5 bits per weight in all
([`quantized.py`](../src/flux/quantized.py)).

```bash
python -m flux.gptq --model DIR --text FILE --out ROUNDED_DIR   # once
python -m flux.server --model ROUNDED_DIR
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

**On a T4 it hardly helps yet.** Qwen2.5-1.5B-Instruct ([numbers](../results/t4_run5/fourbit.json)):

| Requests | float16, 3.09 GB | 4 bits, 0.97 GB | |
|---|---|---|---|
| 1 | 16.8 ms | 15.3 ms | 1.1x |
| 4 | 17.1 ms | 17.0 ms | 1.0x |
| 8 | 17.7 ms | 18.8 ms | 0.9x |
| 16 | 18.7 ms | 33.7 ms | 0.6x |
| 64 | 27.7 ms | 49.7 ms | 0.6x |

The expectation was 1.9x for one user. A single product does get 2.7 times faster, from 0.229 to
0.085 ms, and over all weights that should save 8 ms of a step. It saved 1.5. The likely reason is
the CPU, which takes [11 ms to launch a step](attention.md) in float16. With less to read, the GPU
would be done first and wait for it. That is not measured yet. If it is right, `--graphs` should
help here, although it did nothing in float16, because it launches a step with a single call: about
8 ms for one user, by this [prediction](../results/t4_fourbit_recorded_prediction.json).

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

**Tool calls suffer more than that suggests.** The rounded 1.5B model did the tasks of the Berkeley
Function Calling Leaderboard with the [rules for its calls](schemas.md) switched on
([float16](../results/t4_run5/calls_float16.json), [4 bits](../results/t4_run5/calls_gptq.json)):

| Tasks done right | float16 | 4 bits, GPTQ |
|---|---|---|
| 2,311 that need a call | 71.1% | 67.2% |
| 1,124 that need none | 60.4% | 75.2% |

It calls less often. That is wrong in the first row and right in the second, so the sum of both,
67.6 against 69.8%, says little. In both models about 3% of the tasks suffer from
[a flaw in PyTorch](schemas.md) that flux works around since, so this will be repeated.

**The 7B model is not measured yet.** Rounding it filled the T4 after seven layers. A test then
showed that every layer stayed in memory until Python's garbage collector came by. That is fixed,
but has not run on a T4 again.
