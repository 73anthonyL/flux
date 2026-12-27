[flux](../README.md)

# Several GPUs

## Many requests

```bash
CUDA_VISIBLE_DEVICES=0 python -m flux.server --model DIR --port 8001 &
CUDA_VISIBLE_DEVICES=1 python -m flux.server --model DIR --port 8002 &
python -m flux.router --workers 127.0.0.1:8001 127.0.0.1:8002
```

Each GPU has a prefix cache of its own, so it matters where a request goes. The worker that has
already read the start of a prompt has little left to do, but if all similar prompts go there, they
queue. The router picks the worker with the least left to read, counting what waits there and what
is new in this prompt ([`routing.py`](../src/flux/routing.py)). It learns that only from the
requests and answers that pass by.

**In the simulator,** the traffic is that of Kimi's tool and agent service
([Mooncake traces](https://arxiv.org/abs/2407.00079)), which records when prompts shared their
beginnings. Requests per second and GPU before more than 10% are slow, where slow means a first
token after 2 s or a 99th percentile gap above 0.2 s:

| Routing | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|
| Each worker in turn | 1.1 | 1.1 | 1.2 |
| Fewest unfinished requests | 1.1 | 1.3 | 1.5 |
| **Least left to read** | **1.3** | **2.0** | **2.1** |

Always choosing the longest cached prefix fails at every rate. All prompts share some beginning, so
one worker gets nearly everything. On the conversation trace no routing reaches 90%, because its
longest prompts alone take over 2 seconds to read. There, at 1 request per second on each of 4 GPUs,
95% of first tokens come within 1.3 s, against 3.5 s with the fewest requests and 4.1 s in turn.

**On two T4s** the order is the same ([`t4_run4`](../results/t4_run4/routing.json)). The first 600
requests of that traffic were served twice with each routing, in opposite orders. The part that was
served in time:

| Routing | 2 per second and GPU | 3 per second and GPU | 95% of first tokens, at 3 |
|---|---|---|---|
| Each worker in turn | 85, 87% | 51, 57% | 12.1, 6.9 s |
| Fewest unfinished requests | 88, 89% | 55, 60% | 4.7, 4.7 s |
| **Least left to read** | **90, 94%** | **64, 65%** | **3.3, 3.7 s** |

The [prediction](../results/t4_routing_prediction.json), committed before the run, had the order
right and said 74, 75 and 79% for the first column, and 58, 60 and 64% for the second. So it was too
low at the lower rate and close at the higher one.

- **Changed in the traces:** prompts are shrunk to an eighth to suit a T4, and the tokens are
  random. All recorded times are 3 seconds apart, with up to 47 requests at each, so every group is
  spread at random over its 3 seconds ([`routing.py`](../bench/routing.py)).
- **When a worker fails,** its clients do not notice. Another worker takes over its unfinished
  requests, also those whose answer is already half sent. For that, workers report the tokens behind
  every event they stream. The router passes them on, and the next worker goes on after them, as it
  would with a request of its own that had to give up its memory for a while. A test kills one of
  three busy server processes, and all 90 answers are complete
  ([`test_fleet.py`](../tests/test_fleet.py)). In another one the second worker has a different
  model, and finishes text, JSON for a schema, and tool calls. A request may take down two workers
  at most.
- **Writing the answer again did not work.** That was the first version: the same seed gives the
  same output, so the router only had to leave out what the client had. It passed the test, which
  runs in float32 on a CPU. But in float16 the rounding depends on what else is in the batch, and
  sampled answers soon [come out differently](batch_invariance.md). With two servers and
  Qwen2.5-0.5B on an M1, one server was killed when its 12 answers were half written
  ([`crash.py`](../bench/crash.py), three rounds):

  | Half-sent answers that were completed | Writing them again | Handing over the tokens |
  |---|---|---|
  | Temperature 0.8 | 8 of 36 | 36 of 36 |
  | Temperature 0 | 36 of 36 | 36 of 36 |

[Preble](https://arxiv.org/abs/2407.00023) and Mooncake weigh cached prefixes against load in a
similar way, for larger systems.

## A model too large for one

```bash
python -m flux.server --model DIR --gpus 2
```

Qwen2.5-7B takes 15 GB in float16, which leaves a T4 no room for a KV cache. `--gpus 2` divides the
attention heads and MLP channels of every layer, as [Megatron-LM](https://arxiv.org/abs/1909.08053)
does. Each GPU then needs 8.7 GB, and holds its share of the KV cache. Twice per layer, the two add
up what they computed.

Launching a step keeps a CPU core busy for most of it, so each GPU has a process of its own
([`parallel.py`](../src/flux/parallel.py)). The first one runs the engine and picks the tokens. The
other gets every step as a list of numbers: tokens, positions, blocks. So batching, the prefix
cache, guessing ahead, overlapping and the cache in main memory all work as before, and the tests
compare each of them with a model in one process. If one process dies the other one ends too, so
that a router notices and no GPU keeps its memory occupied.

**On two T4s** a step of the 7B model takes as long as expected for few requests, and longer for many
([numbers](../results/t4_run5/parallel_7b.json),
[prediction](../results/t4_parallel_7b_prediction.json), committed before):

| Qwen2.5-7B on two T4s | Measured | Predicted |
|---|---|---|
| Decode step, 4 requests | 40 ms | 40 ms |
| Decode step, 16 requests | 46 ms | 41 ms |
| Decode step, 32 requests | 57 ms | 43 ms |
| 512 tokens of a prompt | 283 to 309 ms | 171 to 220 ms |

One T4 would need 64 ms, by the same model, if it had the memory. Two do not halve that, because each
step still has to be launched, the output matrix is not divided, and the GPUs wait for each other at
the sums. These take 3.2 ms per step for one request, and 2.9 were guessed.

A single request took 49 to 126 ms in five rounds and was still getting faster, so that number is
not used. It was the first shape to be measured.

**A model that fits on one GPU should stay there.** Qwen2.5-1.5B got slower on two, except for large
batches and prompts ([numbers](../results/t4_run5/parallel.json)):

| Qwen2.5-1.5B | One T4 | Two | Two, predicted |
|---|---|---|---|
| Decode step, 1 request | 17 ms | 23 ms | 15 ms |
| Decode step, 16 requests | 20 ms | 24 ms | 16 ms |
| Decode step, 64 requests | 31 ms | 26 ms | 18 ms |
| 512 tokens of a prompt | 86 to 106 ms | 56 to 68 ms | 57 to 79 ms |

The cost model adds a fixed 4.7 ms for launching a step. But the CPU [needs 11 ms](attention.md),
which only goes unnoticed while the GPU is busy for longer. Half a small model does not keep it busy.
[4-bit weights](four_bits.md) probably meet the same limit. 7 of 8 answers were the same on one GPU
and on two, in float16. On a CPU, Qwen2.5-0.5B gives the same 8 answers in two processes as in one.
