# flux

[![tests](https://github.com/73anthonyL/flux/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/73anthonyL/flux/actions/workflows/test.yml)

An LLM inference engine for Qwen2.5, Qwen3 and Llama 3, written from scratch to be measured and
explained. Many requests share one GPU through continuous batching and a paged KV cache, and a CUDA
kernel attends over the cache blocks in place. The server speaks OpenAI's API.

**[Try it in the browser](https://lu-anthony-73--flux.us-east.modal.run): kill a server in the middle of an answer,
and watch another one finish it.** It runs on a T4 that [starts when you press the button](docs/demo.md).

| | On one Tesla T4 with Qwen2.5-1.5B-Instruct |
|---|---|
| [Throughput](#results-on-a-tesla-t4) | 1,319 tokens/s, 3.6 times Hugging Face's continuous batching |
| [Attention kernel](docs/attention.md) | 3.4 to 5.7 times faster than copying the blocks first |
| [Prefix cache](#results-on-a-tesla-t4) | First token after 0.10 s, not 2.1 s, when chats share 1,024 tokens |
| [Guessing ahead](docs/guessing.md) | Code edits 3.8 times faster for one user, 1.7 times for eight |
| [JSON schemas](docs/schemas.md) | 200 of 200 answers valid, against 156 without the rules; 82% of 2,855 real schemas supported |
| [Weights in 4 bits](docs/four_bits.md) | A token every 7.5 ms for one user, not 16.9, from a third of the memory. Slower from 10 users on, and 3.2% worse in perplexity |
| [Many versions of one model](docs/adapters.md) | 16 requests for 16 LoRA versions in one batch, 10 to 12 times faster than one version after the other |
| [The same answer in any batch](docs/batch_invariance.md) | 24 of 24 sampled answers the same bit for bit, against 6 to 8 without, for steps that take 2.3 to 3.3 times as long |
| [Cost model](docs/cost_model.md) | 6.6% median error on steps it was not fitted to, worse on served traffic |
| [Against vLLM](#against-vllm) | On the same T4, vLLM is 4 to 9% faster between tokens and takes 1.03 to 1.09 times the load of recorded traffic. flux returns the first token sooner |

| | Of the server and the router, on an M1 |
|---|---|
| [When servers die](docs/reliability.md) | 24,414 answers under 35 kills, 19 restarts and 3 freezes, 0 lost or different |
| [When the router dies](docs/reliability.md#when-the-router-itself-dies) | 400 of 400 open answers arrive whole although it is killed three times, 0 of 400 without its keeper. Measured on Linux |
| [On Kubernetes](docs/kubernetes.md) | Servers and routers upgraded, scaled and killed while clients read: 581 answers, 0 lost. Measured on Linux |
| [One router, many streams](docs/reliability.md#one-router-for-many-servers) | 1,600 streams at once without a refused connection, with a quarter of the CPU time of the first version, which had a thread for each |
| [Accuracy](docs/accuracy.md) | The same as Hugging Face within 0.1 points on 4,548 questions, asked by EleutherAI's lm-eval |

[![Server A wrote the first word of an answer, a label says that it died, and server B wrote the rest.](docs/images/demo.png)](#try-it)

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

- **Offline, against Hugging Face's continuous batching:** [1,319 against 363 tokens/s](results/t4_run11/vs_hf.json)
  for 64 prompts of random tokens, with the same 64 outputs. Two earlier versions of flux gave 1,146 and
  [1,184](results/t4_run9/vs_hf.json). In the first of them 3 of the 64 outputs differed. The engines split
  where the two likeliest tokens were at most 0.011 apart in float32, which float16 rounding can
  turn around. For scale, the median gap in the one that agreed for 41 tokens first was 0.71.

### Against vLLM

vLLM 0.36.0 is faster between tokens. flux returns the first token sooner. Both took turns on one T4,
twice. Each cell is flux, then vLLM, in milliseconds, as the mean of the two turns
([numbers](results/t4_run11/serving.json)):

| | Median gap | 99th percentile gap | Median time to first token | 95th percentile |
|---|---|---|---|---|
| Light chat | 16.8 / **15.8** | 61 / **50** | **52** / 78 | **256** / 271 |
| Heavy chat | 23.0 / **21.5** | 90 / **87** | **84** / 111 | 350 / 349 |
| Shared-prompt chat | 20.7 / **19.1** | 91 / **85** | **79** / 101 | **289** / 316 |
| Simulated agents | 24.0 / **22.1** | 115 / **103** | **99** / 126 | 438 / **406** |

On recorded traffic, vLLM took [1.03 to 1.09 times the load](docs/cost_model.md) with 90% of the
requests served in time.

Both got the same requests at the same times, the same KV memory, and at most 512 tokens per step.
vLLM's tokens are timed when its client receives them, flux's when the engine has them, which favors
flux slightly, above all in the time to the first token. The card's power limit holds both back at 66 W.
In [an earlier run](results/t4_run8/clocks.csv) it left flux the higher clock in chat, so without the limit
vLLM's lead would probably be larger.

Released vLLM 0.36.0 falls back to a slow attention path on this GPU
([issue #60821](https://github.com/vllm-project/vllm/issues/60821)). Beating that would prove
nothing, so this is vLLM with the fix from its unmerged
[PR #55380](https://github.com/vllm-project/vllm/pull/55380).

Where flux loses the time:

- **Between tokens**, 6 to 9% here, and 4 to 7% in [a run on another T4](results/t4_run11/serving_first.json).
  Without the two kernels that came out of [tracing both engines](docs/against_vllm.md), it was 13 to 17% and
  9 to 12% in the same runs. So the lead depends on the card, and the kernels closed about half of it.
- **On very long prompts** nobody is ahead any more. In light chat, flux returns the first token sooner for
  prompts of up to 2,048 tokens (33 against 52 ms at 65 to 128 tokens), and as soon as vLLM for the ten
  longer ones (519 against 516 ms).

Raw numbers: [first run](results/t4_run1), [tuning](results/t4_tuning),
[second run](results/t4_run2), [joined weights and guessing](results/t4_forward),
[overlapping and prompt attention](results/t4_prompt),
[both engines on one T4](results/t4_run8), [answers after the mask bug](results/t4_run9),
[kernels for prompts and small operations](results/t4_run11).

## How it works, and what came out

Each topic has a page with the measurements, what went wrong, and what is still open.

**[Attention over scattered blocks](docs/attention.md).** A request's KV cache lies in 16-token
blocks all over the memory. The kernel, in CUDA and in Metal, follows the block table and reads each
history once, with a softmax that is computed on the way. The first version was slower than copying
for a single long request, because it used 2 of the T4's 40 processors. Splitting long histories
made that case five times faster.

<picture> <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention_dark.svg"> <img
alt="Bars for 11 batch shapes. The kernel takes 40 to 203 microseconds per layer, copying takes 168
to 896." src="docs/images/attention_light.svg"> </picture>

**[Guessing ahead](docs/guessing.md).** Text that repeats itself is guessed from the prompt, and one
step checks up to 8 tokens. It makes code edits 3.8 times faster for one user and does nothing for
chat.

**[Output that matches a schema](docs/schemas.md).** A JSON schema becomes an automaton that rules
out wrong tokens on the GPU. It supports 82% of 2,855 real schemas and refuses the others by name.
Where the schema leaves no choice, the text is guessed, so valid answers also come sooner. Tool
calls use the same rules.

**[A bug that only an NVIDIA GPU shows](docs/mask_bug.md).** 3% of the answers began with nonsense. It
came from PyTorch's attention kernel, which shows the last token of a prompt the wrong row of the mask if
33, 65, 97... tokens are read at once. The page tells how it was found, and what it had spoiled.

**[Weights in 4 bits](docs/four_bits.md).** GPTQ rounds the weights, and kernels multiply with the
packed numbers. On an M1 that is 1.8 times faster for one user and slower from 8 users on. On a T4 it
is 2.2 times faster for one user, but only once a step is launched with a single call, because the CPU
was the limit. GPTQ loses 3.2% in perplexity on a 1.5B model, where rounding to the nearest number
loses 9.5%. A 7B model fits on the T4 this way.

**[More cached prompts than fit on the GPU](docs/cached_prompts.md).** Blocks that are evicted go to
main memory and come back when a prompt returns. On a T4 with 16 GB of it, 80% of the requests of a
recorded chat trace were served in time, and 74% without.

**[Several GPUs](docs/several_gpus.md).** A router sends each request where the least is left to
read, given what each GPU has cached. When a server is killed, another one goes on with its
half-sent answers: 36 of 36 were completed on an M1, where the first design managed 8. A model too
large for one GPU can be divided over two: a 7B model takes 40 ms per step on two T4s.

**[When servers die, freeze or restart](docs/reliability.md).** Clients do not notice. A test kills,
freezes and restarts servers under a random mix of everything the API offers, and compares every
answer with that of a server nobody disturbed. It runs on every push. The router is one thread with
an event loop, turns requests away when all servers are full, and finishes what it has when it is
replaced. It can die as well: a second process holds a copy of every connection, and the next router
goes on at the same byte.

**[On Kubernetes](docs/kubernetes.md).** Every push starts a cluster, and upgrades, scales and kills
its servers and routers while clients read. Each answer is compared with what it should be.

**[Many versions of one model](docs/adapters.md).** LoRA adapters for different customers share the
model and the batch. On a T4, sixteen requests for sixteen versions take 27 ms per step, and 322 ms
one version after the other. Two published adapters reach the accuracy that their authors report.

**[The same answer in any batch](docs/batch_invariance.md).** In float16 on a T4, only 6 to 8 of 24
sampled stories came out in a batch as they did alone. The GPU library picks another kernel for
another number of rows, and that one rounds differently. flux measures from which size on this
stops, and fills smaller batches up to it. Then all 24 are the same, bit for bit, while a step takes
2.3 to 3.3 times as long.

**[Predicting how long a step takes](docs/cost_model.md).** The scheduler also runs on a virtual
clock. The model behind it is 6.6% off on single steps of new shapes and 5 to 16% on served ones.
Predictions are committed before a run and stay in the repository, also the wrong ones.

## Try it

```bash
pip install -e ".[server]"
python -m flux.demo --model Qwen/Qwen2.5-0.5B-Instruct --kv-gb 0.2   # http://127.0.0.1:8000
```

This starts two servers behind the router, and a page on which you can kill either of them in the
middle of an answer. The model is downloaded the first time (1 GB). With `--draft-tokens 8` the page
can also run an edit with and without [guessing ahead](docs/guessing.md), and with `--score DIR` it
remembers how many answers were cut off and what became of them. The picture above is from an M1 with
12 other answers in the same batch.

Or as containers, with Prometheus on port 9090 to record what the servers do:

```bash
docker compose up --build --wait
curl http://127.0.0.1:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}]}'
```

This image computes on the CPU. [Every push](.github/workflows/containers.yml) builds it, starts it,
and then [crashes, freezes, unplugs and restarts](docs/reliability.md#the-same-over-a-real-network)
its servers in the middle of an answer.

## Serve a model

```bash
pip install -e ".[server]"
python -m flux.server --model Qwen/Qwen2.5-1.5B-Instruct   # or a directory
curl http://127.0.0.1:8000/v1/chat/completions -d '{"stream": true,
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

`/metrics` has counters and latency histograms for Prometheus.

The API follows OpenAI's chat and text completions, with streaming, `temperature`, `top_p`, `seed`,
`stop`, `logprobs`, `response_format`, `tools` and `tool_choice`. As in vLLM, `structured_outputs`
can limit an answer to a list of texts. Clients that arrive while others are running join the next
step, and a client that disconnects gives its memory back. The random numbers of a request depend
only on its `seed` and the position. In float16 the rounding still depends on who else is being
served, and that is often enough to change a sampled answer.
[`--batch-invariant`](docs/batch_invariance.md) prevents it at a price. The server listens on this
machine only by default and has no authentication. The router can ask for keys (`--api-keys`) and
limit how often a client asks (`--per-minute`) and for how much (`--most-tokens`). Tested with a
tiny model, and by hand with the full 1.5B weights on a T4 ([its
answers](results/t4_run2/server_answers.json)).

Messages are written in the chat format that comes with the model. `chat_template_kwargs` go to that
format, such as `{"enable_thinking": false}` for Qwen3. Tools need a model that calls them the way
Qwen2.5 and Qwen3 do.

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
| `src/flux/prompt_attention.*` | Attention for parts of prompts on the tensor cores of NVIDIA GPUs |
| `src/flux/passes.*` | What lies between the matrix products, in fewer launches with the same bits |
| `src/flux/quantized.*` | 4-bit weights: the Metal and CUDA kernels, and a portable version |
| `src/flux/gptq.py` | Rounds a model to 4 bits with the least harm to its outputs |
| `src/flux/model.py`, `config.py` | Forward pass over a mixed batch of decodes and prompt chunks, and the shapes of the models |
| `src/flux/executor.py` | Runs a step on a real model or on a virtual clock |
| `src/flux/worker.py` | The part of a step that every GPU runs |
| `src/flux/parallel.py` | One model on several GPUs, each with a process of its own |
| `src/flux/adapters.py` | Many LoRA adapters in the same batch |
| `src/flux/invariant.py` | Matrix products that round the same in any batch |
| `src/flux/graphs.py` | Records decode steps, so that one call launches all of their GPU work |
| `src/flux/cost_model.py` | Predicts step time; includes a simpler rival model |
| `src/flux/engine.py` | The serving loop |
| `src/flux/chat.py` | From messages to tokens and back, with the chat format of the model |
| `src/flux/tools.py` | Tool calls, in OpenAI's API and in the format of Qwen2.5 and Qwen3 |
| `src/flux/server.py`, `monitor.py` | OpenAI-compatible HTTP server with streaming, and its metrics |
| `src/flux/router.py`, `routing.py` | One address in front of several servers, and which one gets a request |
| `src/flux/keeper.py` | Holds the clients' connections, so that the router can die |
| `src/flux/limits.py` | API keys, requests per minute, longest answers |
| `src/flux/demo.py`, `demo.html` | The page on which visitors kill servers |
| `src/flux/front.py`, `score.py` | [The public door](docs/demo.md) to these servers, which wakes the GPU, and what visitors did so far |
| `src/flux/cluster.py` | Several simulated engines behind the router |
| `src/flux/workload.py` | Made-up request streams, and replay of recorded traffic |
| `Dockerfile`, `compose.yaml` | Two servers, the router and Prometheus as containers |
| `deploy/kubernetes/` | The same on Kubernetes, with three servers and two routers |
| `deploy/modal_app.py` | The door and a rented GPU behind it, as [the demo](https://lu-anthony-73--flux.us-east.modal.run) runs |
| `bench/` | Every number here and in `docs/`, plus serving runs and a simulated ablation |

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

- Logits match Hugging Face's Qwen2, Qwen3 and Llama for any way of cutting the prompt into chunks,
  with tiny random models. With the real weights of Qwen2.5-0.5B, Qwen3-0.6B and SmolLM2-360M,
  which is a Llama, all 24 greedy answers are the same in float32
  ([`architectures.py`](bench/architectures.py)).
- Batching, sharing, chunking and preemption do not change a request's output tokens, and neither
  does the kernel. This is tested in float32, where rounding hardly ever decides.
- Both kernels match a float32 reference on histories of awkward lengths. Without an NVIDIA GPU,
  the CUDA source runs on CPU threads under a small emulator and is compiled for the T4's
  architecture. That checks its logic. It does not check its speed or how it is launched.
- The kernels for 4-bit weights match a float32 product. With rounding switched off, going through
  the model layer by layer gives every matrix exactly the inputs that it has in the whole model.
- Forty simultaneous HTTP clients get the same text as each would alone.
- A model split over two processes gives the same tokens as a whole one, and if one dies both end.
- With a second cache in main memory, every step finds the right entries in every block it reads.
- Thousands of random requests get the right answer while their servers are killed, frozen and
  restarted ([`soak.py`](bench/soak.py)).
- Under random load, no block leaks, no two requests write the same slot, and nothing writes to
  a shared block.

## Limits

- No other architectures and no mixtures of experts.
- The kernels need float16 and heads whose width is a multiple of 32. Anything else copies.
- Prompt chunks still copy their blocks. Hundreds of queries share that copy, so it matters less.
