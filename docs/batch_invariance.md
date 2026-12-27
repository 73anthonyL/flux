[flux](../README.md)

# The same answer in any batch

Ask a server twice with the same seed, and in float16 the answers often differ. That is not
randomness. A GPU library has several kernels for a matrix product and picks one by the number of
rows, so by how many tokens share the step. Each adds the same numbers in another order, which
rounds differently. After a while one token comes out different, and the rest of the answer follows
it. Thinking Machines Lab
[found this cause](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and
wrote products of their own.

It mattered here because of a crash. A test of the router failed once, and the reason was rounding.
That raised the question of how often this happens with a real model, and the answer undid the way
in which the router [took over half-sent answers](several_gpus.md).

**With `--batch-invariant`, every token gets the same bits whoever else is served.** Qwen2.5-0.5B
wrote 24 stories of 100 tokens on an M1 in float16. This is how many came out exactly as they did
alone ([`invariance.py`](../bench/invariance.py)):

| Written | Temperature 0.8 | with the flag | Temperature 0 | with the flag |
|---|---|---|---|---|
| In batches of 8 | 2 | **24** | 20 | **24** |
| All 24 at once | 3 | **24** | 24 | **24** |
| In batches of 8, with shorter steps and guesses | 2 | **24** | 21 | **24** |

And Qwen2.5-1.5B on a T4 ([numbers](../results/t4_run5/invariance.json)):

| Written | Temperature 0.8 | with the flag | Temperature 0 | with the flag |
|---|---|---|---|---|
| In batches of 8 | 7 | **24** | 22 | **24** |
| All 24 at once | 8 | **24** | 21 | **24** |
| In batches of 8, with shorter steps and guesses | 6 | **24** | 21 | **24** |

## How

**Which operations depend on the batch?** Each one was computed with 22 different numbers of rows.
On the M1, these are the matrix products, and the softmax from more than 48 rows on:

| Operation | Sizes that agree with each other |
|---|---|
| Norm | 1 to 512 |
| Activation | 1 to 512 |
| Rotation | 1 to 512 |
| Softmax | 1 to 48; 64 to 100; 128 to 512 |
| Product for q, k, v | 1 to 9; 12 to 512 |
| Product for o | 1 to 9; 12 to 512 |
| Product for gate, up | 1 to 9; 12 to 512 |
| Product for down | 1 to 9; 12; 16 to 24; 32 to 48; 64 to 512 |
| Product for logits | 1 to 9; 12 to 512 |

So from some size on the library always picks the same kernel. flux measures that size for each
shape when it starts, and fills smaller batches up to it with zeros
([`invariant.py`](../src/flux/invariant.py)). Only sizes that were tried are used. A library that
never settles gets 512 rows every time, and one where even a row's place in the batch matters is
refused. Tokens are drawn for 32 rows at a time.

**Prompts** take the way of decodes: every token is a row with a history of its own, and the kernel
that reads blocks in place handles each row alone. PyTorch's attention rounds differently for every
size of a chunk. In CUDA, the kernel also splits every history into the same number of parts.

**How to miss it.** The first check compared 384 numbers per size and saw no difference where there
was one. The library adds in float32 and rounds the result to float16, so another order shows in
about one of a thousand results. A test that compares logits bit by bit found it. The check now
compares 260,000 numbers per size.

## What it costs

| Qwen2.5-0.5B on an M1 | Ordinary | Invariant | |
|---|---|---|---|
| Decode step, 1 request | 35 ms | 65 ms | 1.9x |
| Decode step, 4 requests | 36 ms | 67 ms | 1.9x |
| Decode step, 16 requests | 60 ms | 67 ms | 1.1x |
| Reading a prompt of 2,048 tokens | 1.2 s | 1.7 s | 1.4x |

| Qwen2.5-1.5B on a T4 | Ordinary | Invariant | |
|---|---|---|---|
| Decode step, 1 request | 20 ms | 56 ms | 2.9x |
| Decode step, 4 requests | 17 ms | 57 ms | 3.3x |
| Decode step, 16 requests | 19 ms | 61 ms | 3.2x |
| Decode step, 64 requests | 30 ms | 69 ms | 2.3x |
| Reading a prompt of 2,048 tokens | 0.43 s | 0.71 s | 1.6x |

On the M1 a single request pays the most, because one token now takes a product with up to 56 rows.
The T4 pays more, because NVIDIA's library settles much later: only from 200 to 512 rows on,
depending on the matrix. The product for down rounds in seven different ways before that.
It is off by default. It does not work together with several GPUs, 4-bit weights or recorded steps.

vLLM has [a mode](https://docs.vllm.ai/en/latest/features/batch_invariance.html) with the same goal
for NVIDIA GPUs from compute capability 8.0 on, which a T4 does not have.
