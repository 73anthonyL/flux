[flux](../README.md)

# Predicting how long a step takes

Partly. It predicts isolated steps well and served traffic less well.

**On the T4**, with constants fitted on that GPU, the median error is 6.6% on unseen step shapes
(3.5% for the three-parameter line) and 5 to 16% on served steps. With the first kernel, served
steps were 7 to 35% off, because the model charges for the total history and that kernel made every
step wait for the longest one.

**A flaw that good averages hid.** Most steps only decode. In the few that also run part of a
prompt behind more than 1,000 tokens of history, the model was 39 to 45% too fast. It assumed that
a prompt's attention runs as fast as a plain matrix product, and it runs at about a ninth of that,
3.7 against 35 TFLOP/s. With a rate of its own, fitted to the same single steps, attention is 4 to
24% too fast on served steps that the fit never saw, and the time of the whole agents run is 3% too
low instead of 18%. Heavy chat hardly improved: its total is still 19% too low. When the simulator
also schedules for itself, the 99th percentile gap was 34 to 54% too low. Now it is between 33% too
low and 11% too high.

**On the M1:**

- **Unseen step shapes:** median error 9.5%. A three-parameter line that knows nothing about
  hardware does slightly better, at 7.3%.
- **Three recorded serving runs:** median step error 12 to 13%. Total busy time was off by +3%,
  +3% and -13%.
- **Time to first token:** 37 to 48% too optimistic every time, and that has a cause.

Calibration repeats each shape on a warm GPU. Real prompts nearly all have different lengths,
and often arrive when the GPU is idle. [`first_use.py`](../bench/first_use.py) times the same kind
of prompt step in each situation:

| | Length seen before | New length |
|---|---|---|
| GPU busy | 41 ms | 48 ms |
| GPU idle for 0.25 s | 52 ms | 59 ms |

The model leaves out both effects. They may be much smaller on a T4, which the notebook checks.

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

## Predicting capacity on real traffic

The workloads in the [README](../README.md) are made up. Microsoft has published an hour of real
chat traffic from Azure, with the time and the lengths of each request but not the text
([dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md),
[Splitwise paper](https://arxiv.org/abs/2311.18677)). It is harder: the median prompt has 1,020
tokens, against 300 in the light and heavy chat there. `--workload azure-chat` replays 300 requests
of it in a row, faster or slower than they really came, with random tokens as text.

**The question:** how many requests per second can one T4 take before more than 10% are slow? Slow
means that the first token takes more than 2 s or the 99th percentile gap is above 0.2 s. The target
is the one the older results used.

**The prediction** needs no serving: the real scheduler runs on a virtual clock, whose step times
come from single steps measured on the T4 ([`capacity.py`](../bench/capacity.py)). In requests per
second:

| Step times from | Requests 1 to 300 | 301 to 600 | 601 to 900 |
|---|---|---|---|
| Roofline cost model | 2.7 | 4.1 | 3.5 |
| Three-parameter line | 2.6 | 3.7 | 3.5 |

These numbers were [committed](../results/t4_capacity_prediction.json) before any run, with
constants from before the joined weights. **The run on the T4** calibrated and predicted again, and
then served the first two parts at seven rates each ([`t4_run4`](../results/t4_run4)):

| | Requests 1 to 300 | 301 to 600 |
|---|---|---|
| Predicted with the roofline model | 2.23 | 3.52 |
| Predicted with the line | 2.09 | 3.11 |
| **Measured** | **2.03** | **2.62** |
| vLLM on the same requests, measured | 3.18 | 4.21 |

- **The prediction is good for one part and poor for the other:** 10% and 35% too high with the
  roofline model, 3% and 19% with the simpler line. As feared, both are too fast on busy steps.
- **vLLM took 1.6 times as many requests,** and this page used to say no more than that. But it was not a
  fair comparison, for two reasons: a setting, and the machines.

**The setting.** flux served at most 64 requests at once, and vLLM 256, which is its default. With 64
running, flux reads no new prompt until one of them ends. At 5 per second that was so in 486 steps, 21
of 109 seconds, while up to 109 requests waited and 70% of the memory was free. A
[second run](../results/t4_run6/capacity.json) served the same requests with up to 256 at once:

| | Requests 1 to 300 | 301 to 600 |
|---|---|---|
| Predicted, [committed](../results/t4_capacity_prediction_at_once.json) before the run | 2.54 | 3.64 |
| **Measured** | **2.71** | **3.68** |

Two rates were repeated with the old limit on the same machine:

| Served in time | At most 64 at once | At most 256 |
|---|---|---|
| Requests 1 to 300, at 2.5 per second | 72% | **98%** |
| Requests 301 to 600, at 3 per second | 99% | 99% |

In the second row there were never more than 61 at once, so the limit did not matter. 256 is the default
now. The chats in the [README](../README.md#against-vllm) never had more than 41 at once, so it does not
concern them.

**The machines.** Kaggle's T4s are not equally fast. With the same code, 2,048 tokens of a prompt took
386 ms on [one](../results/t4_run5/parallel.json) and about 294 ms on
[another](../results/t4_run6/prompt_parts.json). vLLM's 3.18 and 4.21 come from a machine on which steps with a prompt ran 14% faster
than on the one that measured flux's 2.03 and 2.62. The second run had a fast one as well: with the old
limit it served 72% of the requests in time where the first run had managed 42%. So a part of the gain
from 2.03 to 2.71 is the machine, and that the prediction fits so well is partly luck, because its
constants come from the slow one.

**Both on one machine.** In a [third run](../results/t4_run8/serving.json) the engines took turns on one
T4, twice. The means of the two turns:

| Requests 1 to 300, per second | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|
| flux, served in time | 78% | 41% | 40% | 35% |
| vLLM | 97% | 72% | 41% | 40% |

| Requests 301 to 600, per second | 3.5 | 4 | 4.5 | 5 |
|---|---|---|---|---|
| flux, served in time | 69% | 50% | 47% | 29% |
| vLLM | 95% | 66% | 50% | 48% |

**For the same share served in time, vLLM took 1.13 to 1.17 times the load**, in all eight cases where
its rates enclose flux's share. This T4 was a slow one. vLLM's capacity was 2.6 and 3.6 here, not 3.18
and 4.21, and flux was below 90% at the lowest rates already, so its capacity on this machine is not
known. The power limit held the card back in both turns, at 66 W
([clock and power](../results/t4_run8/clocks.csv)).

**With the kernels for prompts and small operations,** both engines took turns again, on two other T4s. The
load at which 90% of the requests are in time, by a straight line between the rates:

| | Requests 1 to 300 | Requests 301 to 600 |
|---|---|---|
| [One T4](../results/t4_run11/serving.json): flux, vLLM | 2.70, 2.79 | 3.65, 3.97 |
| [Another](../results/t4_run11/serving_first.json): flux, vLLM | 2.63, 2.74 | 3.55, 3.70 |

So vLLM takes 1.03 to 1.09 times the load. flux without the kernels did not run on these cards, so how much of
the change comes from the kernels is not known. Above the capacity vLLM keeps more: at 4 requests per
second, 90% against 75% on the first card.

**Where a full step goes** ([`prompt_parts.py`](../bench/prompt_parts.py)): 64 requests that write and
448 tokens of a prompt take 84 ms. More than half, 46 ms, is matrix products. Looking back takes 22 ms,
half for the prompt and half for those that write. About 13 ms go to small operations between them, such as
activations and rotations, each launched on its own. The GPU is idle for 2 ms. This page once said that
flux loses on prompts because its kernel covers only the decode part of a step. In the recorded steps,
what a prompt costs for looking back is 3 to 7% of the time, so that was wrong.

Since then the small operations and attention for prompts have got [kernels of their
own](against_vllm.md), and such steps were 1.08 to 1.13 times as fast in the test. The numbers of this
paragraph are older.

**What fails first, and a better order.** In the simulation it is always the first token. A burst
arrives, a queue forms, and requests that are too late already hold up those that could still be in
time. With `--first-token-target 2`, requests that can still make it go first, judged by how long
they have waited and by what prompts cost in the latest steps
([`scheduler.py`](../src/flux/scheduler.py)). Predicted requests per second:

| Order | Requests 1 to 300 | 301 to 600 | 601 to 900 |
|---|---|---|---|
| As they arrive | 2.7 | 4.1 | 3.5 |
| Those that can be in time first | 3.5 | 5.2 | 4.0 |

The price is paid by the late ones. At 4 per second the longest wait grows from 12 to 32 seconds in
the first window, while the mean falls from 4.9 to 4.0. After 30 seconds a request goes first in any
case. These numbers are simulated as well, and were
[committed](../results/t4_capacity_prediction_in_time.json) before any run on a T4.

**On the T4 it did not raise the capacity that much, but helps a lot beyond it.** The lowest rates
that were tried with this order already had more than 10% slow requests, so its capacity is below
2.5 and 4.0, where 2.9 and 4.3 were predicted right before. Above the capacity it serves about twice
as many in time:

| Part served in time | 2.5 per second | 3 | 3.5 | 4 | 4.5 | 5 |
|---|---|---|---|---|---|---|
| Requests 1 to 300, as they arrive | 42% | 41% | 39% | 34% | | |
| Those that can be in time first | 84% | 75% | 66% | 63% | 60% | |
| Requests 301 to 600, as they arrive | 98% | 65% | 50% | 29% | 28% | 25% |
| Those that can be in time first | | | | 71% | 63% | 55% |

The late ones do pay: 95% of first tokens came within 28 to 44 s, against 10 to 34 s.

[Niyama](https://arxiv.org/abs/2503.22562) moves requests back under overload in a similar way. Its
other idea, chunks as long as the latency target allows, brought nothing here: the best fixed length
is already the default of 512 tokens.

A first try on the M1 failed. At 1 request per second, 100% were predicted to be served well and
34% were. Steps took 0.9 times as long as predicted at the start of the run and 1.4 times at the
end, on a laptop that was short of memory. Prompt steps there also take about 0.2 s, which is
the limit itself, so small errors decide everything.
