[flux](../README.md)

# Guessing ahead

`--draft-tokens 8` turns on speculative decoding without a second model, also known as prompt
lookup. When the last three tokens have occurred before in the request, the tokens that followed
them are guessed to follow again, and the next step checks all the guesses at once
([`speculation.py`](../src/flux/speculation.py)). A request can do without them with
`"guess_ahead": false`.

Reading blocks in place makes this simple. The kernel already gives every row of the batch its own
history length, so a guess is one more row on the same blocks, and its length hides the guesses
after it. On a T4 a step with 16 rows took 3% longer than a step with one.

**How much it helps depends on the text.** Tokens per second on a T4 with up to 8 guesses, for 8
requests of each kind ([`speculate.py`](../bench/speculate.py)):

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
distance is 1.2 to 2.5 ([`speculation.json`](../results/t4_run3/speculation.json)).
