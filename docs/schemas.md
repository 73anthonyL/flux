[flux](../README.md)

# Output that matches a schema

`response_format` with a JSON schema makes the answer a program can rely on. The schema becomes an
automaton over bytes ([`grammar.py`](../src/flux/grammar.py)), and before each token is chosen,
every token that would leave it is ruled out on the GPU
([`constrain.py`](../src/flux/constrain.py)).

**It supports 82% of real schemas**, 2,331 of the 2,855 in the test split of
[JSONSchemaBench](https://arxiv.org/abs/2501.10868), which come from GitHub, Kubernetes and other
sources. For each one the automaton wrote three random texts, and the `jsonschema` package accepted
every one of them ([`structured.py`](../bench/structured.py)). flux was developed on the validation
split. The first run on the test split supported 2,330 and crashed on one, a pattern with Cyrillic
letters.
Support ranges from 97% for simple function calls to 18% for the largest files from GitHub. Two in
five refusals are schemas that would need more than 32,000 states.

**On the T4 every answer was valid.** The model got 200 of the supported schemas, drawn at random
from those that fit into a prompt of 1,024 tokens, and had to write a value for each
([`structured.json`](../results/t4_run3/structured.json)):

| | Valid answers | All 200, eight at once | The first 24, one at a time |
|---|---|---|---|
| Schema only in the prompt | 154 of 200 | 68 s | 59 s |
| Enforced | 200 of 200 | 65 s | 48 s |
| Enforced, and certain text guessed | 200 of 200 | 43 s | 25 s |

Without the rules, 43 of the 154 were wrapped in a Markdown code fence, so only 111 could be parsed
as they came. The times are for whole answers, because the enforced ones are shorter: 18,259 tokens
and not 22,555. Per token, enforcing costs time, with 280 against 331 tokens/s at eight at once.
Guessing brings that to 428.

- **Complete even at the length limit.** The automaton knows how many bytes are still missing from
  each state. A token that leaves too little room for the rest is ruled out as well, so
  `max_tokens` never cuts an answer in half. Only a limit below the shortest possible answer can.
- **Refused, not ignored.** A schema with a part that cannot be guaranteed, such as `uniqueItems`,
  gets an error that names it. Dropping the keyword would let wrong answers through. `oneOf` works
  only if flux can prove that no answer it writes fits two of the alternatives.
- **It feeds the guessing.** Where the schema leaves no choice, such as in the name of a required
  property, the text is offered as a guess, and one step checks all of it.
- **Compiled in a process of its own.** Python runs one thread at a time, so a schema that took 0.6
  s to compile inside the server stopped all other answers for 0.63 s, on the M1 with 16 requests.
  From another process the longest step is 27 ms, against 23 ms with nothing to compile
  ([`stall.py`](../bench/stall.py)).
- **What it does not do.** The answer has the right form, but its content is up to the model.
  Properties come in the order of the schema, and ones the schema does not name are never written.

**Tool calls** use the same rules ([`tools.py`](../src/flux/tools.py)). The model decides freely
whether to call a function. Once it writes the token that announces a call, the name must be one of
the offered functions and the arguments must match its schema. `tool_choice` can demand a call or a
certain function. If a schema is not supported, the arguments are still a JSON object, and a
function marked `strict` is refused instead. OpenAI's Python client was tried by hand with a 0.5B
model: calls to two functions in one reply, streamed or not, their results sent back, and the
answer.

**The rules make calls valid, but hardly more often right.** The 1.5B model did 2,551 tasks of the
Berkeley Function Calling Leaderboard on the T4, judged by its official checker
([`calls.py`](../bench/calls.py), [numbers](../results/t4_run4/calls.json)):

| | Calls that match the schema | Tasks done right | Time to generate |
|---|---|---|---|
| Without rules | 2,814 of 2,962 (95.0%) | 1,793 (70.3%) | 380 s |
| With rules | 3,041 of 3,045 (99.9%) | 1,799 (70.5%) | 388 s |
| With rules, and guessing | 3,088 of 3,092 (99.9%) | 1,825 (71.5%) | 323 s |

Most mistakes are wrong values, which no schema can prevent. When no function fits, the model calls
one anyway in 35 to 37% of 240 tasks, with rules or without.

**These numbers contain a flaw that flux works around since.** The run was repeated to read its
answers. Without rules, 107 prompts had a last chunk of 33, 65, 97... tokens. 102 of the answers to
them began with nonsense, such as `">`, and 31% of the tasks were done right. For all others it was 3
of 3,328 and 69%. PyTorch's attention for NVIDIA GPUs works on 32 tokens at a time. Up to version 2.13, one that
is alone in the last 32 gets the mask of the first one, if heads share their keys as they do here. So
the last token of the prompt could not see the prompt. PyTorch 2.14
[has a fix](https://github.com/pytorch/pytorch/pull/191984), but Kaggle has 2.11, so flux now gives
such a token a second row as company ([`model.py`](../src/flux/model.py)). The flaw hit each row of
the table equally often, about 3% of the tasks. It was not caught before because the tests against
Hugging Face run on a CPU. A run without it is prepared.

**Not explained yet:** guessing should not change what is right, except by rounding, but 14 of its
extra tasks come from one category of 200. The repeated run gave the same 139 and 153. In most of these
tasks the model stops after one call without guesses, and goes on to the next one with them. On an M1
with the 0.5B model, 40 tasks of that category in float16 and 24 in float32 had the same answers with
guessing and without, token for token.

The tests do the same with random schemas made of parts that are easy to combine wrongly. They also
let an untrained model write at a high temperature, where every answer has to be valid. The idea is
that of [Outlines](https://arxiv.org/abs/2307.09702), and
[XGrammar](https://arxiv.org/abs/2411.15100) and
[llguidance](https://github.com/guidance-ai/llguidance) support more of JSON Schema.
