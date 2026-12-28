[flux](../README.md)

# The prompt that could not see itself

On NVIDIA GPUs, 3% of flux's answers began with nonsense such as `">`. The cause was a bug in PyTorch's
attention, in versions 2.5 to 2.13. This page is how it was found, and what it had spoiled.

**The first sign was too good a result.** [Guessing ahead](guessing.md) must not change an answer, except
by rounding. But in one category of the [tool-call benchmark](schemas.md) the model did 153 of 200 tasks
right with guesses and 139 without. The run was repeated with every answer saved, and gave the same 139
and 153.

**The answers showed a pattern.** Some began with nonsense, before a single guess had been made. By
length of the prompt, that was so for 29% of those with 1, 17, 33... tokens and for 1% of the others.
flux reads a prompt in pieces, and a step has room for 512 tokens, so the scheduler was replayed with the
recorded lengths to know the pieces. Then the rule was sharp:

| Last piece of the prompt | Prompts | Began with nonsense |
|---|---|---|
| 33, 65, 97... tokens, one more than a multiple of 32 | 107 | 102 |
| Any other length | 3,328 | 3 |

**The cause.** PyTorch's memory-efficient attention works on 32 queries at a time, and it has a shortcut
for a single query whose heads share their keys: it computes all heads together, as if they were queries.
For that it replaces the distance from one row of the mask to the next by the distance from one head to
the next, which is zero if all heads share a mask. But it asks whether one query is *left*, not whether
there *is* only one. If one is left over after 32, 64, 96..., its row of the mask is then looked up with a
distance of zero, and that is the first row. So the last token of the prompt saw what the first one of its
piece may see, and nothing after that.

**The proof, without flux.** [`mask_flaw.py`](../bench/mask_flaw.py) calls PyTorch's attention with 1 to
300 queries on a T4 and compares it with PyTorch's own plain version
([numbers](../results/t4_run9/mask_flaw.json)). Exactly nine numbers of queries come out wrong: 33, 65,
97, 129, 161, 193, 225, 257 and 289. Each time only the last row is wrong, in float16 and in float32, and
never if each head has its own copy of the keys.

**The way around it.** flux gives such a query a second row as company and drops the result
([`model.py`](../src/flux/model.py)). PyTorch had already fixed the bug in 2.14
([PR #191984](https://github.com/pytorch/pytorch/pull/191984)), which turned up only once the cause was
known. Kaggle still has 2.11.

**What it had spoiled.** Without rules or guesses, on 3,435 tasks:

| Piece of the prompt that was hit | Tasks | Right before | Right now |
|---|---|---|---|
| The last one | 107 | 33 | 72 |
| Only one in the middle | 104 | 46 | 71 |
| None | 3,224 | 2,254 | 2,275 |

- **A piece in the middle does harm too**, only more quietly: a token that saw too little is remembered,
  and all later ones look back at it. The first count left
  these out and came to 3% of the tasks, not 6%.
- **Most of those had 481 tokens.** With 31 answers being written, a step has 512 - 31 = 481 places left
  for a prompt, and that is 15 x 32 + 1.
- **It explains the 153 against 139.** With guesses, a step is filled differently, so other prompts were
  hit. Now both do 158 of 200 right, and 3,374 of all 3,435 answers are the same text with guesses and
  without. Before it was 3,103.
- **A 7B model in 4 bits lost less.** It did 1,853 of the 2,311 tasks that need a call right before, and
  [1,868 now](../results/t4_run10/calls_7b.json).
- **Speeds are not affected.** Results on an M1 are not either, as this kernel is for NVIDIA GPUs only.

**Why the tests missed it.** They compare flux with Hugging Face for every way of cutting a prompt, but on
a CPU. Two tests are new: one imitates the bug on any machine, and one compares prompts of 1 to 100 tokens
on the GPU itself. The model is also wrong often enough by itself that 3% of nonsense did not stand out in
a total.
