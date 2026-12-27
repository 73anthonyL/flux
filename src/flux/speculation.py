"""Guesses the next tokens of a request by finding the same text earlier in it.

Output often repeats its input: code that is being edited, a document that is being quoted, a
field that is being copied into JSON. When the last few tokens have occurred before, whatever
followed them then is a good guess for what follows now. There is no second model to run.

If the output has to match a JSON schema, the schema often says what comes next, such as the name of
the next property. That is guessed first.

The model checks the guesses in the step that computes the next token anyway. A guess is kept only
if it is exactly the token that would have been chosen without it, so guessing changes how fast
an output appears and not what it says.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scheduler import Request

MATCH = 3
"""How many tokens must have occurred before."""


def guess(request: Request, count: int) -> tuple[int, ...]:
    """Up to `count` guesses for the tokens after the last one, or none if it is new text."""
    guide = request.guide
    if guide is None:
        return repeat(request, count)
    # A guess that breaks the rules would leave the model without any token to choose after it.
    if forced := guide.fitting(request.tokens, guide.propose(request.tokens)[:count]):
        return forced
    return guide.fitting(request.tokens, repeat(request, count))


def repeat(request: Request, count: int) -> tuple[int, ...]:
    tokens, seen = request.tokens, request.seen
    # `seen` maps every run of MATCH tokens to where it last ended, except the run at the very
    # end. Each call adds only what is new since the call before.
    for end in range(max(request.indexed, MATCH), len(tokens)):
        seen[tuple(tokens[end - MATCH : end])] = end
    request.indexed = len(tokens)
    start = seen.get(tuple(tokens[-MATCH:]))
    if start is None:
        return ()
    # If the text runs out, it is repeating itself with this period, so go on repeating it.
    period = len(tokens) - start
    return tuple(tokens[start + i % period] for i in range(count))
