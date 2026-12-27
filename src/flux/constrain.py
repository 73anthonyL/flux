"""Rules out the tokens that would break a grammar, on the GPU."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from .grammar import DEAD, Grammar

if TYPE_CHECKING:
    from tokenizers import Tokenizer

MARKS = {"<tool_call>": b"\xfe", "</tool_call>": b"\xff"}
"""Tokens with a meaning of their own, and how a grammar writes them. UTF-8 never uses these bytes,
so the model cannot spell such a token with others, and it cannot appear inside a string."""

AT_ONCE = 32
"""States worked out together. Each takes a few MB on the way for Qwen2.5."""


class Vocabulary:
    """The bytes of every token, laid out so that a GPU can test all tokens at once."""

    LONGEST = 32
    """Longer tokens are never allowed. In Qwen2.5 these are mostly long runs of spaces."""

    def __init__(
        self,
        tokens: Sequence[bytes | None],
        stop_tokens: Iterable[int],
        encode: Callable[[str], list[int]],
        device: torch.device,
    ) -> None:
        self.tokens, self.encode, self.device = tokens, encode, device
        self.stop_tokens = torch.tensor(sorted(stop_tokens), device=device)
        usable = [i for i, t in enumerate(tokens) if t and len(t) <= self.LONGEST]
        usable.sort(key=lambda i: -len(tokens[i]))
        lengths = np.array([len(tokens[i]) for i in usable])
        self.order = torch.tensor(usable, device=device)
        self.nothing = torch.zeros(len(tokens), dtype=torch.int16, device=device)
        # columns[c] holds byte c of every token that has one. Those come first in the order.
        self.columns = [
            torch.tensor([tokens[i][c] for i in usable[:n]], device=device)
            for c in range(self.LONGEST)
            if (n := int((lengths > c).sum()))
        ]

    def after(self, places: Sequence[tuple[Rules, int]]) -> Tensor:
        """For each state and each token, the fewest bytes that are still missing after it, or
        DEAD. All states are worked out together, also those of different grammars."""
        tables = {rules: rules.on_device() for rules, _ in places}
        ends = accumulate(len(table) for table, _ in tables.values())
        starts = dict(zip(tables, [0, *ends], strict=False))
        table, distance = (torch.cat(parts) for parts in zip(*tables.values(), strict=True))
        start = torch.tensor([[starts[rules]] for rules, _ in places], device=self.device)
        states = torch.tensor([[state] for _, state in places], device=self.device)
        ended = distance[start + states] == 0
        states = states.repeat(1, len(self.order))
        for column in self.columns:
            n = len(column)
            states[:, :n] = table[start + states[:, :n], column].long()
        shape = len(places), len(self.tokens)
        missing = torch.full(shape, DEAD, dtype=torch.int16, device=self.device)
        missing[:, self.order] = distance[start + states]
        missing[:, self.stop_tokens] = torch.where(ended, 0, DEAD).short()
        return missing


def token_bytes(tokenizer: Tokenizer, size: int) -> list[bytes | None]:
    """The bytes of each token of a GPT-2 style tokenizer, and None for those not to be used.

    Such a tokenizer writes every byte as one printable character: itself if it is one, or else
    the next unused character from 256 on.
    """
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [b for b in range(256) if b not in printable]
    byte = {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(others)}
    result: list[bytes | None] = [None] * size
    added = tokenizer.get_added_tokens_decoder()
    for text, i in tokenizer.get_vocab(with_added_tokens=False).items():
        data = bytes(byte[c] for c in text) if i not in added else b""
        if data and not any(mark in data for mark in MARKS.values()):
            result[i] = data
    for i, token in added.items():
        result[i] = MARKS.get(token.content)
    return result


class Rules:
    """A grammar for one vocabulary, with what was worked out for the states visited so far."""

    KEEP = 128  # states, of 300 kB each for Qwen2.5

    def __init__(self, grammar: Grammar, vocabulary: Vocabulary) -> None:
        self.grammar, self.vocabulary = grammar, vocabulary
        self.tables: tuple[Tensor, Tensor] | None = None
        self.missing: dict[int, Tensor] = {}
        self.proposals: dict[int, tuple[int, ...]] = {}

    def on_device(self) -> tuple[Tensor, Tensor]:
        """The automaton. Only the thread that runs the model may call this."""
        if self.tables is None:
            device = self.vocabulary.device
            distance = torch.tensor(self.grammar.distance, dtype=torch.int16, device=device)
            self.tables = torch.tensor(self.grammar.table, device=device), distance
        return self.tables

    def advance(self, state: int, token: int) -> int:
        """The next state, or 0 if the token may not follow. Nothing follows a stop token."""
        data = self.vocabulary.tokens[token]
        return self.grammar.walk(state, data) if data else 0

    def keep(self, state: int, missing: Tensor) -> None:
        if len(self.missing) >= self.KEEP:
            self.missing.pop(next(iter(self.missing)))
        self.missing[state] = missing

    def propose(self, state: int) -> tuple[int, ...]:
        """The tokens of the text that must come next, cut as the tokenizer would cut them. The
        model may prefer to cut it differently, which is why these are only guesses."""
        if state not in self.proposals:
            data = self.grammar.forced(state)
            for token, mark in MARKS.items():
                data = data.replace(mark, token.encode())
            forced = data.decode(errors="ignore")
            self.proposals[state] = tuple(self.vocabulary.encode(forced)) if forced else ()
        return self.proposals[state]


Place = tuple[Rules, int, int]
"""The rules of an output, its state, and for how many tokens it still has room."""


def allowed(places: Sequence[Place | None]) -> Tensor:
    """Which tokens may come next at each place, [places, vocabulary]. None allows everything.

    After an allowed token the rest still fits, because every byte is also a token by itself. The
    output is therefore complete even where it reaches its limit. If the limit was too low for
    that from the start, it is ignored here.
    """
    guided = [(rules, state) for rules, state, _ in filter(None, places)]
    vocabulary = guided[0][0].vocabulary
    found = {(rules, state): rules.missing.get(state) for rules, state in guided}
    new = [place for place, missing in found.items() if missing is None]
    for i in range(0, len(new), AT_ONCE):
        part = new[i : i + AT_ONCE]
        for (rules, state), missing in zip(part, vocabulary.after(part), strict=True):
            found[rules, state] = missing.clone()  # else it would hold on to the whole part
            rules.keep(state, found[rules, state])
    rows, limits = [], []
    for place in places:
        if place is None:
            rows.append(vocabulary.nothing)
            limits.append(DEAD)
        else:
            rules, state, room = place
            rows.append(found[rules, state])
            limits.append(min(room, DEAD) if rules.grammar.distance[state] <= room else DEAD)
    limit = torch.tensor(limits, dtype=torch.int16, device=vocabulary.device)
    return torch.stack(rows) < limit[:, None]


FREE = -1
"""The state of an output that no rules apply to yet."""


class Guide:
    """Follows the output of one request through the rules, which other requests may share.

    With a `trigger`, the output is free until that token. The rules then begin with it.
    """

    def __init__(self, rules: Rules, prompt_tokens: int, trigger: int | None = None) -> None:
        self.rules, self.prompt_tokens, self.trigger = rules, prompt_tokens, trigger
        self.states = [1 if trigger is None else FREE]  # after each token of the output so far

    def advance(self, state: int, token: int) -> int:
        if state != FREE:
            return self.rules.advance(state, token)
        return self.rules.advance(1, token) if token == self.trigger else FREE

    def after(self, tokens: Sequence[int]) -> int:
        """The state after all tokens of the request."""
        for token in tokens[self.prompt_tokens + len(self.states) - 1 :]:
            self.states.append(self.advance(self.states[-1], token))
        return self.states[-1]

    def places(self, tokens: Sequence[int], draft: Sequence[int], room: int) -> list[Place | None]:
        """Where the output is, and where it would be after each guess."""
        states = [self.after(tokens)]
        for token in draft:
            states.append(self.advance(states[-1], token))
        return [
            None if state == FREE else (self.rules, state, room - i)
            for i, state in enumerate(states)
        ]

    def propose(self, tokens: Sequence[int]) -> tuple[int, ...]:
        state = self.after(tokens)
        return () if state == FREE else self.rules.propose(state)

    def fitting(self, tokens: Sequence[int], draft: tuple[int, ...]) -> tuple[int, ...]:
        """The guesses before the first one that breaks the rules."""
        state = self.after(tokens)
        for i, token in enumerate(draft):
            state = self.advance(state, token)
            if not state:
                return draft[:i]
        return draft
