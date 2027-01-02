[flux](../README.md)

# Where vLLM is faster, and what closed half of the gap

vLLM 0.36.0 was 7 to 10% faster between tokens on the same T4, and it was not known why. So both engines ran
the same steps in turns under PyTorch's profiler ([`trace_steps.py`](../bench/trace_steps.py),
[numbers](../results/t4_run11/traces.json)). Milliseconds of GPU work in a step where 8 requests write
and the rest of the 512 tokens are prompts:

| | flux before | flux, fused | vLLM |
|---|---|---|---|
| Matrix products | 61.0 | 62.2 | 67.5 |
| Attention | 23.7 | 24.1 | **14.6** |
| All between them | 16.1 | 7.1 | 5.8 |
| Launches between them | 649 | 453 | 229 |
| Whole step | 104.1 | 95.7 | 89.3 |

The guess before the run was the small operations between the matrix products, which vLLM compiles into
few kernels. That was half of the answer. The other half was attention for prompts.

## Fused operations, with the same bits

[`passes.cu`](../src/flux/passes.cu) has two kernels. One rotates queries and keys and writes keys and
values to the cache, all in one pass over memory. The other applies the gate of the MLP.
Together they save 7 launches per layer.

They round where PyTorch rounds, so nothing changes in the answers: on a T4, the logits and the stored
keys and values were equal bit by bit in all 11 kinds of steps that were tried. The compiler's fast math
would have broken that. It changed 2 of the 65,536 possible gates, and is off for this file.

Whole steps got 1.02 to 1.09 times as fast ([numbers](../results/t4_run11/passes.json)). For four of
them the savings had been [predicted](../results/t4_passes_prediction.json): 0.8, 0.8,
6.5 and 6.5 ms. Measured were 0.7, 1.1, 6.8 and 7.4 ms.

## Prompts on the tensor cores

A T4 multiplies small float16 matrices in special units, the tensor cores.
[`prompt_attention.cu`](../src/flux/prompt_attention.cu) uses them for attention, and reads the history
where it lies, so that no blocks are copied. One layer, for a part of a prompt behind the tokens before
it ([numbers](../results/t4_run11/prompt_attention.json)):

| Tokens | Behind | Copying, then PyTorch's attention | This kernel | |
|---|---|---|---|---|
| 64 | 512 | 124 us | 51 us | 2.4x |
| 256 | 1536 | 364 us | 251 us | 1.45x |
| 512 | 512 | 365 us | 248 us | 1.5x |
| 512 | 1536 | 708 us | 489 us | 1.45x |
| 512 | 3584 | 1350 us | 1013 us | 1.3x |
| 128 | 3584 | 360 us | 383 us | 0.94x |

**The [prediction](../results/t4_prompt_attention_prediction.json) was 3 times as fast.** It was right
about the kernel, which does 10 to 12 trillion operations per second behind long histories. But
PyTorch's attention does 7 to 8, where the prediction had assumed 4.

**The first version was hardly faster than PyTorch,** 0.96 to 1.2 times
for 512 tokens behind others. For few tokens behind a long history it was even nearly
4 times slower ([numbers](../results/t4_run11/prompt_attention_tuning.json)). What was wrong was how it brought
the history into the shared memory of a processor. That memory has 32 banks, and threads that want
different words of one bank wait for each other. Threads that load at the same time now write next to
each other, and each starts all of its loads before it waits for the first. The same run compared 24
variants. Three of them are left, chosen by the length of the prompt part.

## All prompts of a step in one launch

A second look beside vLLM showed what was left: flux launched the kernel once for every prompt in a
step, and vLLM once for all. The last 32 tokens of a long prompt make only 6 blocks for the GPU's 40
processors, and everything else waited for them. Now one launch computes all parts. One layer
([numbers](../results/t4_run11/joined.json)):

| Parts of prompts in the step | Copying, then PyTorch's attention | A launch for each | One launch |
|---|---|---|---|
| 16 new messages of 32 tokens, behind 512 each | 1959 us | 694 us | **140 us** |
| 8 short prompts of 64 tokens | 968 us | 125 us | **29 us** |
| 4 new messages of 64 tokens, behind 1024 each | 493 us | 343 us | **150 us** |
| The last 128 of 2048 tokens, and the first 384 of the next | 328 us | 251 us | **237 us** |
| The last 32 of 2048 tokens, and the first 480 of the next | 334 us | 258 us | 253 us |

Many short parts gain the most, and those are what chats bring. A long and a short part gain little:
the short one still has to read its whole history, and the launch waits for it. For the last row, 170 us
had been [predicted](../results/t4_joined_chunks_prediction.json).

How many queries share one copy of the history is chosen by an estimate: the time of the longest block,
or of all blocks on the processors that there are. On the 35 cases measured, the choice is 0.6% slower
than the best on average and 10% at worst. In two runs from before, which had no part in it, it is 0.3%.

## What did not work: both kinds of attention at once

Then most of what was left was attention for requests that write, in steps that also have prompts: 3 ms,
and under 1 ms in vLLM. It waits for memory and the prompt kernel for arithmetic, so they might share the
GPU well. Two streams launched both at once ([`side_by_side.py`](../bench/side_by_side.py)). The
[prediction](../results/t4_side_by_side_prediction.json) was 1.5 to 2.5 ms less per step. Measured were
0.8 ms less to 1.5 ms more ([numbers](../results/t4_run11/side_by_side.json)), so flux still does one after
the other. Whether the GPU ran them side by side at all was not traced.

## What did not work either: even work for all processors

With 256 queries per block, one prompt makes 24 or 32 blocks for the 40 processors, so some have nothing to
do. Blocks of other sizes can fill all of them, and requests that write can join as blocks of one token. The
[prediction](../results/t4_even_blocks_prediction.json) was 1.4 to 1.5 times as fast for long prompt parts.
It also named what would prove it wrong: 40 smaller blocks that take as long as 24 large ones. That is what
happened ([numbers](../results/t4_run11/even_blocks.json)). 512 tokens behind 1,536 took 508 us, and 487 before.
Once more than about 20 blocks run, each gets slower, so they wait for something that they share.

Attention alone was 1.25 to 1.6 times as fast with the requests that write in the same launch, in four of five
cases, and 0.7 times in the fifth. In whole steps nothing was left of it: 0.92 to 1.00 times as fast in the five
kinds of steps with prompts. So none of this is in flux.

## Checks

This kernel does change bits, since it adds in another order. Its largest error against float32 was
as large as that of PyTorch's attention in the same test. For 64 prompts, the answers were the same as those
of Hugging Face, all 64 of them ([numbers](../results/t4_run11/vs_hf.json)).

Tests run the real kernel source on the CPU, with the tensor cores emulated after the tables in
NVIDIA's manual. 63 bugs were planted in it and around it. At first a missing barrier went unnoticed,
because the emulator ran all warps in step. Now each warp runs ahead as far as it can, and all are
caught.

## In serving

flux without the two kernels, flux with them, and vLLM took turns with the same requests, twice on each of two
T4s. The median time between two tokens, in milliseconds:

| | flux before | flux now | vLLM | vLLM ahead by |
|---|---|---|---|---|
| **One T4** ([numbers](../results/t4_run11/serving.json)) | | | | before, now |
| Light chat | 17.9 | 16.8 | 15.8 | 13%, 6% |
| Heavy chat | 24.6 | 23.0 | 21.5 | 14%, 7% |
| Shared-prompt chat | 22.0 | 20.7 | 19.1 | 15%, 8% |
| Simulated agents | 25.8 | 24.0 | 22.1 | 17%, 9% |
| **Another T4**, still a launch for each prompt ([numbers](../results/t4_run11/serving_first.json)) | | | | |
| Light chat | 17.6 | 16.8 | 15.9 | 11%, 5% |
| Heavy chat | 24.7 | 23.5 | 22.7 | 9%, 4% |
| Shared-prompt chat | 22.0 | 20.7 | 19.9 | 11%, 4% |
| Simulated agents | 26.1 | 24.8 | 23.2 | 12%, 7% |

**About half of the gap is closed, and the rest is still there.** How large it is depends on the card, so one
run would have told only a part of this. On the first T4 the 99th percentile of the gaps fell by 9 to 22%, and
the median time to the first token by 11 to 22%.

The [prediction](../results/t4_fused_serving_prediction.json) had 0.95 of the time for the median and 0.87 for
the 99th percentile. Measured were 0.93 to 0.94, and 0.78 to 0.91. It also said that vLLM would be ahead by at
most 4%, which is wrong on both cards.

**What is left.** A last trace, with one launch for all prompts
([numbers](../results/t4_run11/traces_joined.json)), for steps where 8 requests write and the rest are prompts:

| Milliseconds per step | flux before | flux now | vLLM |
|---|---|---|---|
| Matrix products | 52.7 | 60.8 | 61.6 |
| Attention | 20.2 | 17.9 | **13.4** |
| All between them | 14.9 | 5.7 | 5.7 |
| Launches between them | 642 | 272 | 230 |
| Whole step | 90.0 | 86.4 | 81.4 |

The small operations are no longer behind. Attention is, by 4.5 ms. The matrix products are the same in all
three, but they take longer the less there is between them: the card is at its power limit, and a chip that
waits less has to run at a lower clock. So a part of every gain is lost again. A step had been
[predicted](../results/t4_joined_chunks_prediction.json) at 1.01 times vLLM's time, and takes 1.03 to 1.10 times
as long within a turn.
