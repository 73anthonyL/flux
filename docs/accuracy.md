# Does the engine change what the model knows?

An engine can be fast and quietly wrong: a cache that mixes up two prompts, or a kernel that rounds
badly, still writes fluent text. So the model was tested through the server, by a program that knows
nothing about flux. EleutherAI's [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) asks
over the public API how likely each possible answer is, 32 requests at a time. The same program runs
the model in Hugging Face's Transformers for comparison.

Qwen2.5-0.5B-Instruct on an M1, in float16, with no examples in the prompt:

| Right answers | Questions | Hugging Face | flux | flux, 4 bits (GPTQ) |
|---|---|---|---|---|
| ARC-Easy | 2,376 | 65.45% | 65.49% | 63.64% |
| ARC-Challenge | 1,172 | 30.72% | 30.72% | 29.78% |
| HellaSwag, the first 1,000 | 1,000 | 40.6% | 40.6% | 40.2% |
| **The same answer as Hugging Face** | 4,548 | | **99.8%** | 88.7% |

- **The other 0.2% are rounding.** The log probability of a whole answer differs by 0.016 in the
  median and by at most 0.2. In 11 of 4,548 questions that is enough to make another answer the
  likeliest.
- **lm-eval's second measure,** which allows for the length of the answers, differs by at most 0.13
  points.
- **Rounding to 4 bits costs up to two points** and changes one answer in nine, partly from wrong to
  right. The standard error is 1.0 to 1.6 points for each number, but all three went down.
- **The numbers themselves are low** because this is a very small model. What counts here is that
  both engines get the same ones.

To repeat it, with a server on port 8000:

```bash
python -m flux.server --model DIR
lm_eval --model local-completions --tasks arc_easy,arc_challenge --batch_size 1 --log_samples \
  --output_path out/flux --model_args "model=NAME,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=32,tokenized_requests=True,tokenizer_backend=huggingface,tokenizer=DIR"
lm_eval --model hf --model_args pretrained=DIR,dtype=float16 --tasks arc_easy,arc_challenge \
  --batch_size 16 --log_samples --output_path out/hf
python bench/compare_lm_eval.py --runs "Hugging Face=out/hf" "flux=out/flux" --out FILE
```

lm-eval needs `echo` together with `logprobs`, the part of OpenAI's older API that reports how
likely the tokens of the prompt were. Such a request reads its whole prompt even if the start is
cached, because the cache holds no probabilities.
