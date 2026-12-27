[flux](../README.md)

# Many versions of one model

A LoRA adapter turns a model into a specialist by adding a small change to each of its matrices.
For Qwen2.5-0.5B the change takes 27 MB and the model 1.0 GB. So one GPU can hold many specialists, if
they share the model. Sharing the memory is easy. The question is how to share the *time*.

**One after the other is slow.** A step for one request costs almost as much as a step for sixteen,
because both read all the weights once. If every request wants another version and each version gets
steps of its own, batching is gone.

**So flux mixes them.** The large product with the model's own weights is the same for everybody.
Only the small change differs. The adapters in use lie one after the other in memory, as if they were
one adapter with a large rank. Every token is multiplied by all of them, and in between a mask sets
to zero what belongs to the others ([`adapters.py`](../src/flux/adapters.py)):

    y = x W + ((x A) * mine) B

That is three launches per product for any number of adapters. Going through the adapters one by one
would take two for each. Copying the right adapter next to each token would read it from memory
again for every token. [S-LoRA](https://arxiv.org/abs/2311.03285) and
[Punica](https://arxiv.org/abs/2310.18547) solved this with CUDA kernels of their own, which also
skip the products with the others' adapters. This needs no kernel, but it computes them.

## What it costs

A decode step for 16 requests on an M1, with adapters of rank 16 that change every matrix
([`adapters.py`](../bench/adapters.py)):

| Versions in the batch | Mixed | One version after the other | |
|---|---|---|---|
| 1 | 73 ms | 59 ms | 0.8x |
| 2 | 71 ms | 79 ms | 1.1x |
| 4 | 73 ms | 150 ms | 2.0x |
| 8 | 77 ms | 292 ms | 3.8x |
| 16 | 86 ms | 569 ms | 6.6x |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/adapters_dark.svg">
  <img alt="Two lines from 1 to 16 versions. One after the other rises from 59 to 569 ms, one batch from 73 to 86 ms." src="images/adapters_light.svg">
</picture>

The last row is the point: sixteen customers with sixteen models get 6.6 times the speed. With a
single version, building it into the weights would be better, since the change costs 14 ms per
step.

**On a T4 the gain is larger,** 11.8 times for sixteen versions. Qwen2.5-1.5B, 16 requests
([numbers](../results/t4_run5/adapters.json)):

| Versions in the batch | Mixed | Predicted | One version after the other | Predicted | |
|---|---|---|---|---|---|
| 1 | 27 ms | 21 ms | 19 ms | 18 ms | 0.7x |
| 4 | 28 ms | 21 ms | 71 ms | 71 ms | 2.6x |
| 8 | 27 ms | 22 ms | 140 ms | 141 ms | 5.1x |
| 16 | 27 ms | 24 ms | 322 ms | 282 ms | 11.8x |

32 requests for 32 versions take 37 ms mixed and 645 ms one after the other. The
[prediction](../results/t4_adapters_prediction.json) was committed before the run. It was close for one
version after the other, and too low for mixed steps: the adapters cost 8 ms of a step, not 3 to 6.
The 322 ms may be a slow moment, since 32 requests for 16 versions took 281. That would make it 10x.

## Does it give the right answers?

Tests compare every version with a model into which its change was built, for all three kinds of
model, in float32. The outputs are the same, also when there are more versions than places on the
GPU, with overlapping steps, with guesses, and with cached prompts in main memory.

And two adapters that others trained reach the accuracy that they report. Both were served in the
same batches, together with requests for the plain model
([`published_adapters.py`](../bench/published_adapters.py), Qwen2.5-0.5B in float16 on an M1):

| Adapter | Task | Test set | Reported | With flux |
|---|---|---|---|---|
| [Banking77](https://huggingface.co/MuzammilAhmad/banking77-qwen2.5-0.5b-lora) | Sort messages to a bank into 77 kinds | 3,080 messages | 90.7% | 91.7% |
| none, the plain model | The same | The same | 25.2% | 24.6% |
| [News](https://huggingface.co/9mark9/fin-lora-news-qwen2.5-0.5b) | Judge tweets about companies | 2,388 tweets | 86.6% | 85.4% |

The first author measured with 4-bit weights in another program. The second one compares only the
scores of the labels' first tokens. Read in that way, the answers of flux are right for 86.6%. The
table has the way in which a client would ask, with the three labels as a list of allowed texts.

## The rest of the server

- **Places.** The GPU has room for some adapters (`--adapters-at-once`), and the others wait in main
  memory. The scheduler never lets more versions run than there are places. A new one takes the place
  that was not used for the longest time.
- **Cached prompts** belong to one version, because the entries depend on the weights. The name of
  the version is part of the key, in the server and in the router. So the router sends requests for
  a version to a server that has worked for it before.
- **Clients** choose a version with `model`, as in vLLM:

```bash
python -m flux.server --model Qwen2.5-0.5B-Instruct --adapters bank=DIR news=DIR
curl http://127.0.0.1:8000/v1/chat/completions -d '{"model": "bank", "messages": [...]}'
```

- **An answer can be limited to a list of texts**, which is what a classifier needs:
  `"structured_outputs": {"choice": ["Bearish", "Bullish", "Neutral"]}`.
- **Files** are those of Hugging Face's PEFT. What flux would apply wrongly is refused, such as DoRA
  or changed embeddings. Adapters do not work with split models, recorded steps or
  `--batch-invariant`.
