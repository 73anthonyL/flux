# flux

[![tests](https://github.com/73anthonyL/flux/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/73anthonyL/flux/actions/workflows/test.yml)

An LLM inference engine for Qwen2.5, written from scratch to be measured and explained. Many
requests share one GPU through continuous batching and a paged KV cache, and a CUDA kernel attends
over the cache blocks in place. The server speaks OpenAI's API.

| | On one Tesla T4 with Qwen2.5-1.5B-Instruct |
|---|---|
| [Throughput](#results-on-a-tesla-t4) | 1,146 tokens/s, 3.2 times Hugging Face's continuous batching |
| [Attention kernel](#a-weakness-the-first-run-exposed-and-the-fix) | 3.4 to 5.7 times faster than copying the blocks first |
| [Prefix cache](#results-on-a-tesla-t4) | First token after 0.10 s, not 2.1 s, when chats share 1,024 tokens |
| [Guessing ahead](#guessing-ahead) | Code edits 3.8 times faster for one user, 1.7 times for eight |
| [JSON schemas](#output-that-matches-a-schema) | 200 of 200 answers valid, against 154 without the rules; 82% of 2,855 real schemas supported |
| [Cost model](#does-the-cost-model-work) | 6.6% median error on steps it was not fitted to, worse on served traffic |
| [Against vLLM](#against-vllm) | vLLM is faster on nearly every measure, by 20 to 32% between tokens in chat |

```mermaid
flowchart LR
    H["HTTP server<br>OpenAI API, streaming"] --> S["Scheduler<br>who runs, how many tokens"]
    S <--> K["KV cache<br>blocks, sharing, eviction"]
    S -->|plan of a step| M["Model<br>CUDA or Metal kernel"]
    M --> C["Next tokens<br>schema mask, sampling"]
    C --> S
    S -->|same plan| V["Cost model<br>on a virtual clock"]
```

The same scheduler runs on the GPU and in the simulator. It works on CPUs, Apple M1 and NVIDIA T4.
The techniques are established ones; see [prior art](docs/planning/PRIOR_ART.md) for who did them
first.

## Results on a Tesla T4

Qwen2.5-1.5B-Instruct in float16 on one Kaggle T4. The shared-prompt chat workload is 300
requests arriving at 3 per second, each starting with the same 1024 tokens. Every row is the
same engine with one thing changed:

| | Median gap between tokens | 99th percentile gap | Median time to first token |
|---|---|---|---|
| flux | 27 ms | 123 ms | 0.10 s |
| Copying attention instead of the kernel | 55 ms | 178 ms | 0.15 s |
| Whole prompts first, up to 2048 tokens per step | 28 ms | 229 ms | 0.09 s |
| No prefix cache | 121 ms | 145 ms | 2.1 s |
| Static batching | 32 ms | 45 ms | 6.4 s |

- **Offline, against Hugging Face's continuous batching:** 1146 against 362 tokens/s for 64
  prompts of random tokens, with 61 of 64 outputs identical. In the other 3 the engines split
  where the two likeliest tokens were at most 0.011 apart in float32, which float16 rounding can
  turn around. For scale, the median gap in the one that agreed for 41 tokens first was 0.71.

### Against vLLM

vLLM 0.36.0 is faster on nearly every measure. Each cell is flux, then vLLM, in milliseconds:

| | Median gap | 99th percentile gap | Median time to first token | 95th percentile |
|---|---|---|---|---|
| Light chat | 19.5 / **15.6** | 76 / **46** | **60** / 72 | 299 / **237** |
| Heavy chat | 26.9 / **20.3** | 115 / **79** | 112 / **102** | 533 / **308** |
| Shared-prompt chat | 27.3 / **18.7** | 123 / **78** | 100 / **95** | 443 / **280** |
| Simulated agents | 29.4 / **21.0** | 164 / **100** | 144 / **113** | 804 / **412** |

Both got the same requests at the same times, the same KV memory, and at most 512 tokens per step.
flux's numbers are from before the joined weights described below. With vLLM's own step size of
2048 its median gaps are the same, but its 99th percentile gap in
heavy chat is 139 ms. vLLM's tokens are timed when its client receives them, flux's when the engine
has them, which favors flux slightly. Each workload ran once.

Released vLLM 0.36.0 falls back to a slow attention path on this GPU
([issue #60821](https://github.com/vllm-project/vllm/issues/60821)). Beating that would prove
nothing, so this is vLLM with the fix from its unmerged
[PR #55380](https://github.com/vllm-project/vllm/pull/55380).

Where flux loses the time:

- **Between tokens**, to the CPU: see "What limited a step then" below.
- **On long prompts.** In light chat, flux returns the first token sooner for prompts of up to 512
  tokens (41 against 50 ms at 65 to 128 tokens) and later for longer ones (628 against 476 ms above
  2048). Each 512-token chunk of a prompt costs more the more history it attends to. Prompt chunks
  do not use the kernel described below; they go through PyTorch's attention.

### A weakness the first run exposed, and the fix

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

"First kernel" comes from an earlier run than the other two columns. The kernel is now 3.4 to 5.7
times faster than copying on all 11 shapes measured, and a whole decode step is 1.20 to 1.59
times faster. Its settings are the best of 30 that [`tune_cuda.py`](bench/tune_cuda.py) compared.
Within that sweep, splitting took 1 x 2048 from 203 to 39 us, and the extra loads added nothing
there. They help where there is little to split: 1 x 256 went from 45 to 38 us.

**Was that really the cause?** If every step waited for its longest history, step time should
follow the longest history before the fix and the total history after it. So a line through the
number of requests and one of the two was fitted to the decode steps of three workloads and tested
on the fourth ([`explain_steps.py`](bench/explain_steps.py)):

| Median error on the unseen workload | First kernel | Now |
|---|---|---|
| Longest history in the batch | 2.5 to 5.3% | 4.5 to 11.3% |
| Total history of the batch | 7 to 27% | 3.0 to 5.2% |

Shared-prompt chat is the exception: there both lines now do about equally well (4.5 and 5.2%).
The workload with the longest histories, simulated agents, gained the most: its median gap between
tokens went from 48 to 29 ms.

**What limited a step then** was the CPU, for small batches. With one request, it spent 16 of
19 ms launching work, and the GPU needed only 2.5 ms more to finish
([`step_parts.py`](bench/step_parts.py)). So weights that multiply the same input were joined, and
rotating queries and keys went from 14 operations to 3. A layer now takes 19 launches on the GPU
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
runs the one before, and new tokens go from one step to the next without passing through the CPU.
On the T4, decode steps got 1.01 to 1.04 times faster ([`launching.py`](bench/launching.py)). In
served chat the median gap fell by about 3.5%, but the first token came 17 to 23% later, because a new
request has to wait for the step that is already launched. The reason fits the numbers above:
launching is itself the limit, so not waiting for the GPU saves little. It stays off by default.

**The third answer is not measured yet.** With `--graphs`, decode steps are recorded as CUDA graphs
when the server starts, and then launched with a single call
([`graphs.py`](src/flux/graphs.py)). A graph repeats the same work on the same addresses, so each
step is padded to one of 50 shapes. The rows that pad it write into a spare block that belongs to
nobody.

Raw numbers: [first run](results/t4_run1), [tuning](results/t4_tuning),
[second run](results/t4_run2), [joined weights and guessing](results/t4_forward),
[overlapping and prompt attention](results/t4_prompt).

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

`/metrics` has counters and latency histograms for Prometheus.

The API follows OpenAI's chat and text completions, with streaming, `temperature`, `top_p`, `seed`,
`response_format`, `tools` and `tool_choice`. Clients that arrive while others are running join the
next step, and a client that disconnects gives its memory back. A seeded output does not depend on
who else is being served. It listens on this machine only by default and has no authentication.
Tested with a tiny model, and by hand with the full 1.5B weights on a T4 ([its
answers](results/t4_run2/server_answers.json)).

## Guessing ahead

`--draft-tokens 8` turns on speculative decoding without a second model, also known as prompt
lookup. When the last three tokens have occurred before in the request, the tokens that followed
them are guessed to follow again, and the next step checks all the guesses at once
([`speculation.py`](src/flux/speculation.py)).

Reading blocks in place makes this simple. The kernel already gives every row of the batch its own
history length, so a guess is one more row on the same blocks, and its length hides the guesses
after it. On a T4 a step with 16 rows took 3% longer than a step with one.

**How much it helps depends on the text.** Tokens per second on a T4 with up to 8 guesses, for 8
requests of each kind ([`speculate.py`](bench/speculate.py)):

| | One at a time | | Eight at once | |
|---|---|---|---|---|
| Edit a Python function | 59 to 224 | 3.8x | 329 to 580 | 1.8x |
| Quote from a documentation page | 59 to 88 | 1.5x | 181 to 263 | 1.5x |
| Chat, with nothing to copy | 61 to 65 | 1.07x | 414 to 412 | 1.00x |

A guess is kept only if it is the token that would have been chosen anyway. This also holds for
sampled output, because a request's random numbers depend only on its seed and the position. The
tests compare outputs with and without guessing, under preemption, sampling and stop tokens, and
find no difference.

An earlier run gave 3.85x and 1.73x for the edits.

On the T4 all edited functions were the same with and without guessing, but half of the chat answers
were not, and one of the quotes. The cause is rounding. A step with more rows rounds differently in
float16, which can turn a near tie around. In all 14 places where two answers part, the two tokens
were the likeliest ones and at most 0.02 apart when computed again in float32, where the usual
distance is 1.2 to 2.5 ([`speculation.json`](results/t4_run3/speculation.json)).

## Output that matches a schema

`response_format` with a JSON schema makes the answer a program can rely on. The schema becomes an
automaton over bytes ([`grammar.py`](src/flux/grammar.py)), and before each token is chosen, every
token that would leave it is ruled out on the GPU ([`constrain.py`](src/flux/constrain.py)).

**It supports 82% of real schemas**, 2,331 of the 2,855 in the test split of
[JSONSchemaBench](https://arxiv.org/abs/2501.10868), which come from GitHub, Kubernetes and other
sources. For each one the automaton wrote three random texts, and the `jsonschema` package accepted
every one of them ([`structured.py`](bench/structured.py)). flux was developed on the validation
split. The first run on the test split supported 2,330 and crashed on one, a pattern with Cyrillic
letters.
Support ranges from 97% for simple function calls to 18% for the largest files from GitHub. Two in
five refusals are schemas that would need more than 32,000 states.

**On the T4 every answer was valid.** The model got 200 of the supported schemas, drawn at random from
those that fit into a prompt of 1,024 tokens, and had to write a value for each
([`structured.json`](results/t4_run3/structured.json)):

| | Valid answers | All 200, eight at once | The first 24, one at a time |
|---|---|---|---|
| Schema only in the prompt | 154 of 200 | 68 s | 59 s |
| Enforced | 200 of 200 | 65 s | 48 s |
| Enforced, and certain text guessed | 200 of 200 | 43 s | 25 s |

Without the rules, 43 of the 154 were wrapped in a Markdown code fence, so only 111 could be parsed as
they came. The times are for whole answers, because the enforced ones are shorter: 18,259 tokens and
not 22,555. Per token, enforcing costs time, with 280 against 331 tokens/s at eight at once. Guessing
brings that to 428.

- **Complete even at the length limit.** The automaton knows how many bytes are still missing from
  each state. A token that leaves too little room for the rest is ruled out as well, so
  `max_tokens` never cuts an answer in half. Only a limit below the shortest possible answer can.
- **Refused, not ignored.** A schema with a part that cannot be guaranteed, such as `uniqueItems`,
  gets an error that names it. Dropping the keyword would let wrong answers through. `oneOf` works
  only if flux can prove that no answer it writes fits two of the alternatives.
- **It feeds the guessing.** Where the schema leaves no choice, such as in the name of a required
  property, the text is offered as a guess, and one step checks all of it.
- **Compiled in a process of its own.** Python runs one thread at a time, so a schema that took 0.6 s
  to compile inside the server stopped all other answers for 0.63 s, on the M1 with 16 requests.
  From another process the longest step is 27 ms, against 23 ms with nothing to compile
  ([`stall.py`](bench/stall.py)).
- **What it does not do.** The answer has the right form, but its content is up to the model.
  Properties come in the order of the schema, and ones the schema does not name are never written.

**Tool calls** use the same rules ([`tools.py`](src/flux/tools.py)). The model decides freely
whether to call a function. Once it writes the token that announces a call, the name must be one of
the offered functions and the arguments must match its schema. `tool_choice` can demand a call or a
certain function. If a schema is not supported, the arguments are still a JSON object, and a
function marked `strict` is refused instead. OpenAI's Python client was tried by hand with a 0.5B
model: calls to two functions in one reply, streamed or not, their results sent back, and the
answer. [`calls.py`](bench/calls.py) will show on the Berkeley Function Calling Leaderboard's tasks
whether the rules also make more calls right. That has not run on the T4 yet.

The tests do the same with random schemas made of parts that are easy to combine wrongly. They also
let an untrained model write at a high temperature, where every answer has to be valid. The idea is
that of [Outlines](https://arxiv.org/abs/2307.09702), and
[XGrammar](https://arxiv.org/abs/2411.15100) and
[llguidance](https://github.com/guidance-ai/llguidance) support more of JSON Schema.

## Weights in 4 bits

With few users, a GPU spends most of a decode step reading the weights once. In 4 bits there is
less to read. Every 32 weights in a row share a scale and an offset, 5 bits per weight in all
([`quantized.py`](src/flux/quantized.py)).

```bash
python -m flux.gptq --model DIR --text FILE --out ROUNDED_DIR   # once
python -m flux.server --model ROUNDED_DIR
```

**The kernels multiply with the 4-bit numbers directly**, in Metal and in CUDA
([`quantized.metal`](src/flux/quantized.metal), [`quantized.cu`](src/flux/quantized.cu)). Up to 4
tokens on an M1, or 8 with CUDA, share what is read. That helps small batches only: every token needs
its own arithmetic, and unpacking comes on top. When a step has many tokens, as with a prompt, the
matrix is restored to float16 for the moment and the ordinary product does the rest.

Decode steps of Qwen2.5-0.5B-Instruct on an M1 ([`fourbit.py`](bench/fourbit.py)):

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
[`gptq.py`](src/flux/gptq.py) implements [GPTQ](https://arxiv.org/abs/2210.17323). It runs ordinary
web text through the model, one layer in memory at a time, and rounds the columns of a matrix one
after the other. After each, the columns that are left are changed to make up for the error. The
measure is perplexity, here on the first 40,960 tokens of WikiText-2's test split, where lower is
better ([`quality.py`](bench/quality.py)):

| Qwen2.5-0.5B-Instruct | Perplexity | | Same likeliest token as float16 |
|---|---|---|---|
| float16 | 13.82 |  |  |
| 4 bits, each weight to the nearest number | 15.51 | +12.2% | 80% |
| 4 bits, GPTQ | 14.45 | +4.6% | 88% |

The smallest model of the family is the hardest one to round. T4 results, for the 1.5B model
and for the 7B model, whose float16 weights alone would fill the GPU, are not measured yet.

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
and often arrive when the GPU is idle. [`first_use.py`](bench/first_use.py) times the same kind
of prompt step in each situation:

| | Length seen before | New length |
|---|---|---|
| GPU busy | 41 ms | 48 ms |
| GPU idle for 0.25 s | 52 ms | 59 ms |

The model leaves out both effects. They may be much smaller on a T4, which the notebook checks.

## Predicting capacity on real traffic

The workloads above are made up. Microsoft has published an hour of real chat traffic from Azure,
with the time and the lengths of each request but not the text
([dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md),
[Splitwise paper](https://arxiv.org/abs/2311.18677)). It is harder: the median prompt has 1,020
tokens, against 300 in the light and heavy chat above. `--workload azure-chat` replays 300 requests
of it in a row, faster or slower than they really came, with random tokens as text.

**The question:** how many requests per second can one T4 take before more than 10% are slow? Slow
means that the first token takes more than 2 s or the 99th percentile gap is above 0.2 s. The target
is the one the older results used.

**The prediction** needs no serving: the real scheduler runs on a virtual clock, whose step times
come from single steps measured on the T4 ([`capacity.py`](bench/capacity.py)). In requests per
second:

| Step times from | Requests 1 to 300 | 301 to 600 | 601 to 900 |
|---|---|---|---|
| Roofline cost model | 2.7 | 4.1 | 3.5 |
| Three-parameter line | 2.6 | 3.7 | 3.5 |

**Not measured on a T4 yet.** These numbers were
[committed](results/t4_capacity_prediction.json) before the run, with constants from before the
joined weights. The run will calibrate and predict again before it serves anything. Both models are
too fast on busy recorded runs, so the real capacity may be lower.

**What fails first, and a better order.** In the simulation it is always the first token. A burst
arrives, a queue forms, and requests that are too late already hold up those that could still be in
time. With `--first-token-target 2`, requests that can still make it go first, judged by how long
they have waited and by what prompts cost in the latest steps
([`scheduler.py`](src/flux/scheduler.py)). Predicted requests per second:

| Order | Requests 1 to 300 | 301 to 600 | 601 to 900 |
|---|---|---|---|
| As they arrive | 2.7 | 4.1 | 3.5 |
| Those that can be in time first | 3.5 | 5.2 | 4.0 |

The price is paid by the late ones. At 4 per second the longest wait grows from 12 to 32 seconds in
the first window, while the mean falls from 4.9 to 4.0. After 30 seconds a request goes first in any
case. These numbers are simulated as well, and were
[committed](results/t4_capacity_prediction_in_time.json) before any run on a T4.
[Niyama](https://arxiv.org/abs/2503.22562) moves requests back under overload in a similar way. Its
other idea, chunks as long as the latency target allows, brought nothing here: the best fixed length
is already the default of 512 tokens.

A first try on the M1 failed. At 1 request per second, 100% were predicted to be served well and
34% were. Steps took 0.9 times as long as predicted at the start of the run and 1.4 times at the
end, on a laptop that was short of memory. Prompt steps there also take about 0.2 s, which is
the limit itself, so small errors decide everything.

## More cached prompts than fit on the GPU

8 GB hold the KV entries of 280,000 tokens, and on real traffic most prompts are evicted before
somebody needs them again. With `--main-memory-gb 16` the server keeps evicted blocks in main memory
and copies them back when a prompt returns. Copying the entries of 1,000 tokens should take a T4
about 2.4 ms, at a guess of 12 GB/s. By the cost model, computing them takes 140 ms.

**In the simulator,** one T4 gets the traffic of Kimi's tool and agent service and of its chat
([Mooncake traces](https://arxiv.org/abs/2407.00079), changed as described in the next section):

| | Tools: prompt tokens cached | Requests/s before 10% are slow | 95% of first tokens at 1.5/s | Chat: prompt tokens cached | 95% of first tokens at 1/s |
|---|---|---|---|---|---|
| GPU only, 8 GB | 35% | 0.91 | 4.4 s | 8% | 5.5 s |
| and 16 GB of main memory | 44% | 1.13 | 3.4 s | 21% | 4.4 s |
| and 64 GB of main memory | 49% | 1.21 | 3.0 s | 31% | 4.2 s |

The step that brings a block back is planned before it runs, so the copies are planned with it
([`kv_cache.py`](src/flux/kv_cache.py)): first everything that is about to be overwritten goes out,
then what is needed comes in, and then the model runs. On an NVIDIA GPU all of that is queued in this
order and nobody waits for it. The tests follow which tokens every block and slot was written for,
under random load with a tiny cache, and compare the outputs of a real model.

**Not measured on a T4 yet.** A run is prepared and its
[prediction](results/t4_main_memory_prediction.json) committed ([`main_memory.py`](bench/main_memory.py)). On an M1,
where the GPU shares its memory with the CPU and this is only good for trying it out, prompts of 2,600
tokens that came back were answered in 0.5 s and not in 2.1 s.
[CachedAttention](https://arxiv.org/abs/2403.19708), Mooncake and
[LMCache](https://github.com/LMCache/LMCache) do this for larger systems, and also use disks.

## Several GPUs: many requests

```bash
CUDA_VISIBLE_DEVICES=0 python -m flux.server --model DIR --port 8001 &
CUDA_VISIBLE_DEVICES=1 python -m flux.server --model DIR --port 8002 &
python -m flux.router --workers 127.0.0.1:8001 127.0.0.1:8002
```

Each GPU has a prefix cache of its own, so it matters where a request goes. The worker that has
already read the start of a prompt has little left to do, but if all similar prompts go there, they
queue. The router picks the worker with the least left to read, counting what waits there and what
is new in this prompt ([`routing.py`](src/flux/routing.py)). It learns that only from the requests
and answers that pass by.

**In the simulator,** the traffic is that of Kimi's tool and agent service
([Mooncake traces](https://arxiv.org/abs/2407.00079)), which records when prompts shared their
beginnings. Requests per second and GPU before more than 10% are slow, by the target used above:

| Routing | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|
| Each worker in turn | 1.1 | 1.1 | 1.2 |
| Fewest unfinished requests | 1.1 | 1.3 | 1.5 |
| **Least left to read** | **1.3** | **2.0** | **2.1** |

Always choosing the longest cached prefix fails at every rate. All prompts share some beginning, so
one worker gets nearly everything. On the conversation trace no routing reaches 90%, because its
longest prompts alone take over 2 seconds to read. There, at 1 request per second on each of 4 GPUs,
95% of first tokens come within 1.3 s, against 3.5 s with the fewest requests and 4.1 s in turn.

- **Changed in the traces:** prompts are shrunk to an eighth to suit a T4, and the tokens are
  random. All recorded times are 3 seconds apart, with up to 47 requests at each, so every group is
  spread at random over its 3 seconds ([`routing.py`](bench/routing.py)).
- **Not measured yet.** A run on two T4s is prepared, and its
  [prediction](results/t4_routing_prediction.json) was committed first. With two GPUs the gain
  should be small.
- **When a worker fails,** its clients do not notice. Another worker takes over its unfinished
  requests, also those whose answer is already half sent. The same seed gives the same output, so
  the other worker writes the answer again and the router leaves out what the client has. It
  compares the two on the way, and breaks the answer off if they differ. A test kills one of three
  busy server processes, and all 90 answers come out as if nothing had happened
  ([`test_fleet.py`](tests/test_fleet.py)). A request may take down two workers at most.
- **That holds in float32 only.** In float16, every batch rounds a little differently, and one other
  token early on changes the rest. Of 24 stories of 100 tokens that Qwen2.5-0.5B wrote on an M1 at
  temperature 0.8, only 2 came out the same in a batch of 8 as alone, and 12 with `top_p` 0.9. So on
  a GPU, most half-sent answers would be broken off.

[Preble](https://arxiv.org/abs/2407.00023) and Mooncake weigh cached prefixes against load in a
similar way, for larger systems.

## Several GPUs: a model too large for one

```bash
python -m flux.server --model DIR --gpus 2
```

Qwen2.5-7B takes 15 GB in float16, which leaves a T4 no room for a KV cache. `--gpus 2` divides the
attention heads and MLP channels of every layer, as [Megatron-LM](https://arxiv.org/abs/1909.08053)
does. Each GPU then needs 8.7 GB, and holds its share of the KV cache. Twice per layer, the two add
up what they computed.

Launching a step keeps a CPU core busy for most of it, so each GPU has a process of its own
([`parallel.py`](src/flux/parallel.py)). The first one runs the engine and picks the tokens. The
other gets every step as a list of numbers: tokens, positions, blocks. So batching, the prefix
cache, guessing ahead, overlapping and the cache in main memory all work as before, and the tests
compare each of them with a model in one process. If one process dies the other one ends too, so
that a router notices and no GPU keeps its memory occupied.

**Not measured on T4s yet.** The cost model expects 39 ms for a step of the 7B model on two T4s. One
T4 would need 64 ms if it had the memory. It is not half, because each step still has to be launched
(4.7 ms), the output matrix is not divided (4.6 ms), and the sums take time (2.9 ms, a guess). The
[prediction](results/t4_parallel_7b_prediction.json) is committed. On a CPU, Qwen2.5-0.5B gives the
same 8 answers in two processes as in one.

## Layout

| File | What it does |
|---|---|
| `src/flux/paged_attention.*` | Decode attention: the Metal and CUDA kernels, and the copying version |
| `src/flux/kv_cache.py` | Which block holds which tokens, sharing, eviction |
| `src/flux/scheduler.py` | Who runs in each step, and for how many tokens |
| `src/flux/speculation.py` | Guesses the next tokens from repeated text |
| `src/flux/grammar.py`, `schemas.py`, `patterns.py` | Turns a JSON schema into an automaton |
| `src/flux/compiler.py` | Compiles schemas in a process of its own |
| `src/flux/constrain.py` | Rules out the tokens that would leave the automaton |
| `src/flux/quantized.*` | 4-bit weights: the Metal and CUDA kernels, and a portable version |
| `src/flux/gptq.py` | Rounds a model to 4 bits with the least harm to its outputs |
| `src/flux/model.py` | Qwen2 forward pass over a mixed batch of decodes and prompt chunks |
| `src/flux/executor.py` | Runs a step on a real model or on a virtual clock |
| `src/flux/worker.py` | The part of a step that every GPU runs |
| `src/flux/parallel.py` | One model on several GPUs, each with a process of its own |
| `src/flux/graphs.py` | Records decode steps, so that one call launches all of their GPU work |
| `src/flux/cost_model.py` | Predicts step time; includes a simpler rival model |
| `src/flux/engine.py` | The serving loop |
| `src/flux/tools.py` | Tool calls, in OpenAI's API and in Qwen2.5's own format |
| `src/flux/server.py`, `monitor.py` | OpenAI-compatible HTTP server with streaming, and its metrics |
| `src/flux/router.py`, `routing.py` | One address in front of several servers, and which one gets a request |
| `src/flux/cluster.py` | Several simulated engines behind the router |
| `src/flux/workload.py` | Made-up request streams, and replay of recorded traffic |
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
- The kernels for 4-bit weights match a float32 product. With rounding switched off, going through the
  model layer by layer gives every matrix exactly the inputs that it has in the whole model.
- Forty simultaneous HTTP clients get the same text as each would alone.
- A model split over two processes gives the same tokens as a whole one, and if one dies both end.
- With a second cache in main memory, every step finds the right entries in every block it reads.
- Under random load, no block leaks, no two requests write the same slot, and nothing writes to
  a shared block.

## Limits

- Qwen2 architecture only. The server has no stop strings or log probabilities.
- The kernels need float16 and heads whose width is a multiple of 32. Anything else copies.
- Prompt chunks still copy their blocks. Hundreds of queries share that copy, so it matters less.
