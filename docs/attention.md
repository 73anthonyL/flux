[flux](../README.md)

# Attention over scattered blocks

KV memory is split into 16-token blocks, so a request's history is scattered. The simple way to
attend over it is to copy the blocks into one contiguous buffer, padded to the longest request,
and call PyTorch's attention. That passes over the history three times. The kernel follows the
block table and reads each request's own history once.

It gets away with one pass by computing the softmax online: it keeps the largest score so far
and rescales its running sums when a larger one appears. The header of
[`paged_attention.metal`](../src/flux/paged_attention.metal) explains how the work is divided.
[`paged_attention.cu`](../src/flux/paged_attention.cu) is the same algorithm in CUDA.

Measured on an M1 with random weights in a small model (12 layers, 4 query heads per KV head, 64
channels each):

| Requests x longest history | Attention, copying | Attention, in place | | Whole step |
|---|---|---|---|---|
| 1 x 1024 | 0.66 ms | 0.15 ms | 4x | 1.3x faster |
| 4 x 2048 | 2.50 ms | 0.20 ms | 13x | 2.5x faster |
| 16 x 1024 | 5.19 ms | 0.32 ms | 16x | 3.5x faster |
| 64 x 256 | 5.24 ms | 0.21 ms | 25x | 3.0x faster |

The kernel reaches at most about 60% of the M1's 68 GB/s, so it is not at the memory limit.

## A weakness the first run on a T4 exposed, and the fix

The first kernel gave each request one thread block per KV head. A single request then used 2 of
the GPU's 40 processors, and it was slower than copying. Long histories are now split between
thread blocks, whose partial softmax results are merged by the same online rule. Each warp also
starts several memory loads before it waits for the first. One layer of attention on the T4:

| Requests x longest history | Copying | First kernel | Now |
|---|---|---|---|
| 1 x 2048 | 284 us | 443 us | 50 us |
| 4 x 2048 | 361 us | 379 us | 75 us |
| 16 x 2048 | 585 us | 261 us | 148 us |
| 64 x 1024 | 896 us | 269 us | 203 us |

<picture> <source media="(prefers-color-scheme: dark)" srcset="images/attention_dark.svg"> <img
alt="Bars for 11 batch shapes. The kernel takes 40 to 203 microseconds per layer, copying takes 168
to 896." src="images/attention_light.svg"> </picture>

"First kernel" comes from an earlier run than the other two columns. The kernel is now 3.4 to 5.7
times faster than copying on all 11 shapes measured, and a whole decode step is 1.20 to 1.59
times faster. Its settings are the best of 30 that [`tune_cuda.py`](../bench/tune_cuda.py) compared.
Within that sweep, splitting took 1 x 2048 from 203 to 39 us, and the extra loads added nothing
there. They help where there is little to split: 1 x 256 went from 45 to 38 us.

**Was that really the cause?** If every step waited for its longest history, step time should
follow the longest history before the fix and the total history after it. So a line through the
number of requests and one of the two was fitted to the decode steps of three workloads and tested
on the fourth ([`explain_steps.py`](../bench/explain_steps.py)):

| Median error on the unseen workload | First kernel | Now |
|---|---|---|
| Longest history in the batch | 2.5 to 5.3% | 4.5 to 11.3% |
| Total history of the batch | 7 to 27% | 3.0 to 5.2% |

Shared-prompt chat is the exception: there both lines now do about equally well (4.5 and 5.2%).
The workload with the longest histories, simulated agents, gained the most: its median gap between
tokens went from 48 to 29 ms.

**What limited a step then** was the CPU, for small batches. With one request, it spent 16 of 19 ms
launching work, and the GPU needed only 2.5 ms more to finish
([`step_parts.py`](../bench/step_parts.py)). So weights that multiply the same input were joined,
and rotating queries and keys went from 14 operations to 3. A layer now takes 19 launches on the GPU
and not 34. Both versions took turns on one T4, 60 rounds or more per shape:

| Requests x longest history | Before | Joined | |
|---|---|---|---|
| 1 x 256 | 18.9 ms | 16.3 ms | 1.16x |
| 16 x 1024 | 22.4 ms | 19.6 ms | 1.14x |
| 64 x 256 | 28.0 ms | 25.8 ms | 1.08x |
| 16 x 256, and 256 tokens of a prompt | 61.9 ms | 61.4 ms | 1.01x |

It does nothing for steps that carry part of a prompt, where the GPU is the limit. Three further
changes, among them a CUDA kernel for the norm, gained about 1% at best and were dropped.

**A second answer did not pay off.** `--overlap` plans and launches each step while the GPU still
runs the one before, and new tokens go from one step to the next without passing through the CPU. On
the T4, decode steps got 1.01 to 1.04 times faster ([`launching.py`](../bench/launching.py)). In
served chat the median gap fell by about 3.5%, but the first token came 17 to 23% later, because a
new request has to wait for the step that is already launched. It stays off by default.

**Neither did a third, which shows that the limit had moved.** With `--graphs`, decode steps are
recorded as CUDA graphs when the server starts, and then launched with a single call
([`graphs.py`](../src/flux/graphs.py)). A graph repeats the same work on the same addresses, so each
step is padded to one of 50 shapes. The rows that pad it write into a spare block that belongs to
nobody. If launching were still the limit, small batches would get much faster. They did not:

| Requests x longest history | As before | Overlapped | Recorded | Both |
|---|---|---|---|---|
| 1 x 256 | 16.6 ms | 16.1 ms | 16.1 ms | 15.9 ms |
| 16 x 256 | 18.8 ms | 18.5 ms | 18.8 ms | 18.8 ms |
| 64 x 256 | 29.3 ms | 29.3 ms | 30.0 ms | 29.8 ms |

Served chat did not change either ([numbers](../results/t4_run4)). Since the weights are joined, one
request takes 11 ms to launch, and then the CPU waits 8 ms more for the GPU. So the GPU is the limit
even there. Its memory explains most of that: the weights are 3.1 GB, which takes at least 9.6 ms at
the 320 GB/s of the data sheet. Only smaller weights can change that, or more tokens per step.
`--graphs` stays off by default. [In 4 bits](four_bits.md) the weights are small enough: there it
brings a step for one request from 17.4 to 7.5 ms.

**Prompts have a kernel of their own by now.** A part of a prompt brings many tokens that look back at
the same history, so there the arithmetic is the limit and not the memory. How that kernel uses the
tensor cores, and what it brought, is on [the page about vLLM](against_vllm.md).

## Against Hugging Face, on the M1

32 prompts, 32 new tokens each, the same weights in both engines
([`compare_hf.py`](../bench/compare_hf.py)). flux produced 327 tokens/s and Hugging Face's
continuous batching 191, and **all 32 outputs were identical**. Treat the ratio loosely: this is
a small random model on a laptop GPU that Hugging Face's engine is not tuned for.
