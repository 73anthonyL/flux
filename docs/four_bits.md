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
([`quantized.metal`](../src/flux/quantized.metal), [`quantized.cu`](../src/flux/quantized.cu)). Up to 4
tokens on an M1, or 8 with CUDA, share what is read. That helps small batches only: every token needs
its own arithmetic, and unpacking comes on top. When a step has many tokens, as with a prompt, the
matrix is restored to float16 for the moment and the ordinary product does the rest.

Decode steps of Qwen2.5-0.5B-Instruct on an M1 ([`fourbit.py`](../bench/fourbit.py)):

| Requests | float16, 0.99 GB | 4 bits, 0.31 GB | |
|---|---|---|---|
| 1 | 31 ms | 18 ms | 1.8x |
| 2 | 32 ms | 24 ms | 1.3x |
| 4 | 33 ms | 30 ms | 1.1x |
| 8 | 40 ms | 52 ms | 0.8x |
| 16 | 60 ms | 89 ms | 0.7x |

So it is for one or a few users, or for a model that would not fit otherwise. From 8 requests on it was
slower here. The gain is also smaller than the 3.0x of a single product with one token, because
attention, sampling and launching the work take as long as before.

**Which numbers to round to matters as much as how many bits there are.**
[`gptq.py`](../src/flux/gptq.py) implements [GPTQ](https://arxiv.org/abs/2210.17323). It runs ordinary
web text through the model, one layer in memory at a time, and rounds the columns of a matrix one
after the other. After each, the columns that are left are changed to make up for the error. The
measure is perplexity, here on the first 40,960 tokens of WikiText-2's test split, where lower is
better ([`quality.py`](../bench/quality.py)):

| Qwen2.5-0.5B-Instruct | Perplexity | | Same likeliest token as float16 |
|---|---|---|---|
| float16 | 13.82 |  |  |
| 4 bits, each weight to the nearest number | 15.51 | +12.2% | 80% |
| 4 bits, GPTQ | 14.45 | +4.6% | 88% |

On multiple-choice tests GPTQ costs up to two points: 63.6 instead of 65.5% on ARC-Easy, 29.8 instead
of 30.7% on ARC-Challenge, 40.2 instead of 40.6% on HellaSwag ([accuracy](accuracy.md)).

The smallest model of the family is the hardest one to round. T4 results, for the 1.5B model
and for the 7B model, whose float16 weights alone would fill the GPU, are not measured yet.
