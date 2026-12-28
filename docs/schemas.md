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
([`structured.json`](../results/t4_run9/structured.json)):

| | Valid answers | All 200, eight at once | The first 24, one at a time |
|---|---|---|---|
| Schema only in the prompt | 156 of 200 | 64 s | 55 s |
| Enforced | 200 of 200 | 64 s | 47 s |
| Enforced, and certain text guessed | 200 of 200 | 41 s | 24 s |

Without the rules, 42 of the 156 were wrapped in a Markdown code fence, so only 114 could be parsed
as they came. The times are for whole answers, because the enforced ones are shorter: 18,687 tokens
and not 22,288. Per token, enforcing costs time, with 294 against 350 tokens/s at eight at once.
Guessing brings that to 448.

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

**The rules make calls valid, but not more often right.** The 1.5B model did 3,435 tasks of the
Berkeley Function Calling Leaderboard on the T4, judged by its official checker
([`calls.py`](../bench/calls.py), [numbers](../results/t4_run9/calls.json)):

| | Calls that match the schema | Tasks done right | Time to generate |
|---|---|---|---|
| Without rules | 3,198 of 3,445 (92.8%) | 2,418 (70.4%) | 493 s |
| With rules | 3,527 of 3,535 (99.8%) | 2,386 (69.5%) | 534 s |
| With rules, and guessing | 3,525 of 3,533 (99.8%) | 2,386 (69.5%) | 458 s |

Most mistakes are wrong values, which no schema can prevent. When no function fits, the model calls
one anyway in 39 to 40% of 1,124 tasks, with rules or without. Compiling the schemas took another 80 s.

An earlier run gave 1 to 3 points less. It suffered from [a bug in PyTorch](mask_bug.md) that hid a part
of some prompts from the model, and that this benchmark brought to light.

The tests do the same with random schemas made of parts that are easy to combine wrongly. They also
let an untrained model write at a high temperature, where every answer has to be valid. The idea is
that of [Outlines](https://arxiv.org/abs/2307.09702), and
[XGrammar](https://arxiv.org/abs/2411.15100) and
[llguidance](https://github.com/guidance-ai/llguidance) support more of JSON Schema.
