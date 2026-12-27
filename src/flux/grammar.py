"""Makes the model write JSON that matches a schema.

A schema is compiled into an automaton that reads one byte at a time. After the output so far it is
in some state, and the state says which bytes may follow. A token may follow if all its bytes can,
one after the other, so every state has a mask over the vocabulary. Before a token is chosen, the
logits of all tokens outside the mask are set to minus infinity.

The automaton may allow less than the schema does, but never more. For example, properties come in
the order of the schema, spaces are placed as `json.dumps` places them, and properties that the
schema does not name are never written. A schema that uses more of JSON Schema than this file knows
is refused, because ignoring a keyword could let a wrong answer through.

Often a state leaves no choice: after `{"` only the first key can follow. `Grammar.forced` returns
such text, and `speculation.py` offers it as guesses.
"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from . import patterns
from .patterns import Unsupported
from .schemas import (
    KEYWORDS,
    RESTRICTING,
    count,
    exclusive,
    has_type,
    implied_types,
    limits,
    merged,
    target,
)

if TYPE_CHECKING:
    pass

MARKS = {"<tool_call>": b"\xfe", "</tool_call>": b"\xff"}
"""Tokens with a meaning of their own, and how a grammar writes them. UTF-8 never uses these bytes,
so the model cannot spell such a token with others, and it cannot appear inside a string."""

MAX_STATES = 32_000
ANY_DEPTH = 2
"""Where a schema allows any value, nesting stops here. Without a limit it would take a stack."""
REF_DEPTH = 3
"""How often a schema that contains itself may be opened inside itself."""


DEAD = 32_767
"""The distance to the end from where no end can be reached. It fits 16 bits."""


LENGTHS = (None, 1000, 250)
"""If a schema with a large `maxLength` needs too many states, strings with a limit are written with
at most this many characters. They are still valid."""


class TooLarge(Unsupported):
    """The automaton would need more than MAX_STATES."""


class TooDeep(Unsupported):
    """This part would have to contain itself again. Where it is optional, it is left out."""


def one_of(data: Iterable[int]) -> int:
    """A set of bytes as a number with one bit for each."""
    return sum(1 << b for b in set(data))


DIGIT, NONZERO = one_of(b"0123456789"), one_of(b"123456789")
CONTINUATION = one_of(range(0x80, 0xC0))
PLAIN = one_of(set(range(0x20, 0x80)) - set(b'"\\'))
WIDE = [  # UTF-8 beyond ASCII: only the shortest form of real code points
    (one_of(range(0xC2, 0xE0)), CONTINUATION),
    (one_of([0xE0]), one_of(range(0xA0, 0xC0)), CONTINUATION),
    (one_of([*range(0xE1, 0xED), 0xEE, 0xEF]), CONTINUATION, CONTINUATION),
    (one_of([0xED]), one_of(range(0x80, 0xA0)), CONTINUATION),
    (one_of([0xF0]), one_of(range(0x90, 0xC0)), CONTINUATION, CONTINUATION),
    (one_of(range(0xF1, 0xF4)), CONTINUATION, CONTINUATION, CONTINUATION),
    (one_of([0xF4]), one_of(range(0x80, 0x90)), CONTINUATION, CONTINUATION),
]


class Builder:
    """An automaton under construction, which may be in several states at once.

    Each method starts at a state, adds what may be read from there, and returns the state after it.
    """

    def __init__(self, root: object, longest: int | None = None) -> None:
        self.longest = longest  # characters in a string that has a limit
        self.root = root
        self.edges: list[list[tuple[int, int]]] = []  # state -> (bytes, next state)
        self.jumps: list[list[int]] = []  # state -> states reached without reading anything
        self.open_refs: list[str] = []

    def state(self) -> int:
        if len(self.edges) >= MAX_STATES:
            raise TooLarge("the schema is too large")
        self.edges.append([])
        self.jumps.append([])
        return len(self.edges) - 1

    def read(self, at: int, *steps: int) -> int:
        for allowed in steps:
            after = self.state()
            self.edges[at].append((allowed, after))
            at = after
        return at

    def data(self, at: int, data: bytes) -> int:
        return self.read(at, *(1 << b for b in data))

    def text(self, at: int, text: str) -> int:
        return self.data(at, text.encode())

    def either(self, at: int, ways: Iterable[Callable[[int], int]]) -> int:
        after = self.state()
        for way in ways:
            begin = self.state()
            self.jumps[at].append(begin)
            self.jumps[way(begin)].append(after)
        return after

    def repeat(self, at: int, once: Callable[[int], int], low: int = 0, high: int | None = None):
        for _ in range(low):
            at = once(at)
        after = self.state()
        if high is None:
            loop = self.state()
            self.jumps[at].append(loop)
            self.jumps[once(loop)].append(loop)
            self.jumps[loop].append(after)
            return after
        for _ in range(high - low):
            self.jumps[at].append(after)
            at = once(at)
        self.jumps[at].append(after)
        return after

    def listed(self, at: int, once: Callable[[int], int], low: int = 0, high: int | None = None):
        """`once`, repeated with commas in between."""
        if high is not None and high < max(low, 1):
            if high < low:
                raise Unsupported("a minimum is above its maximum")
            return at

        def another(at: int) -> int:
            return once(self.text(at, ", "))

        def some(at: int) -> int:
            return self.repeat(
                once(at), another, max(low, 1) - 1, None if high is None else high - 1
            )

        return some(at) if low else self.either(at, [some, lambda at: at])

    # What JSON values look like

    def character(self, at: int) -> int:
        """One character of a string. Control characters need `\\u`, which is never written."""
        after = self.state()
        self.edges[at].append((PLAIN, after))
        for *first, last in [*WIDE, (1 << ord("\\"), one_of(b'"\\/bfnrt'))]:
            self.edges[self.read(at, *first)].append((last, after))
        return after

    def characters(self, at: int, allowed: Iterable[int], all_wide: bool) -> int:
        """One character of a set, or if `all_wide` also any character beyond ASCII."""
        after = self.state()
        quoted = [c for c in allowed if chr(c) in '"\\']
        wide = [] if all_wide else [c for c in allowed if c >= 0x80 and not 0xD800 <= c < 0xE000]
        plain = one_of(c for c in allowed if 0x20 <= c < 0x80 and c not in quoted)
        if not (plain or quoted or wide or all_wide):
            raise Unsupported("a pattern with only control characters")
        if plain:
            self.edges[at].append((plain, after))
        for text in ["\\" + chr(c) for c in quoted] + [chr(c) for c in wide]:
            *first, last = text.encode()
            self.edges[self.read(at, *(1 << b for b in first))].append((1 << last, after))
        for *first, last in WIDE if all_wide else []:
            self.edges[self.read(at, *first)].append((last, after))
        return after

    def string(self, at: int, low: int = 0, high: int | None = None) -> int:
        return self.text(self.repeat(self.text(at, '"'), self.character, low, high), '"')

    def integer(self, at: int) -> int:
        at = self.either(at, [lambda at: self.text(at, "-"), lambda at: at])
        return self.either(
            at,
            [
                lambda at: self.text(at, "0"),
                lambda at: self.repeat(self.read(at, NONZERO), lambda at: self.read(at, DIGIT)),
            ],
        )

    def number(self, at: int) -> int:
        def digits(at: int) -> int:
            return self.repeat(at, lambda at: self.read(at, DIGIT), low=1)

        def exponent(at: int) -> int:
            at = self.read(at, one_of(b"eE"))
            return digits(self.either(at, [lambda at: self.read(at, one_of(b"+-")), lambda at: at]))

        at = self.integer(at)
        at = self.either(at, [lambda at: digits(self.text(at, ".")), lambda at: at])
        return self.either(at, [exponent, lambda at: at])

    def anything(self, at: int, depth: int = ANY_DEPTH) -> int:
        ways = [self.string, self.number]
        ways += [lambda at, t=t: self.text(at, t) for t in ("true", "false", "null")]
        if depth:

            def inner(at: int) -> int:
                return self.anything(at, depth - 1)

            ways += [lambda at: self.array(at, inner), lambda at: self.mapping(at, inner)]
        return self.either(at, ways)

    def array(self, at: int, item: Callable[[int], int], low: int = 0, high: int | None = None):
        return self.text(self.listed(self.text(at, "["), item, low, high), "]")

    def mapping(self, at: int, value: Callable[[int], int], low: int = 0, high: int | None = None):
        def entry(at: int) -> int:
            return value(self.text(self.string(at), ": "))

        return self.text(self.listed(self.text(at, "{"), entry, low, high), "}")

    def fields(self, at: int, fields: list[tuple[str, object, bool]]) -> int:
        """An object with these keys in this order: (key, schema of the value, required)."""
        none_yet: int | None = self.text(at, "{")  # no comma before the next key
        some = self.state()  # a comma before the next key
        for key, schema, required in fields:
            after, begin = self.state(), self.state()
            try:
                end = self.value(self.text(begin, json_text(key) + ": "), schema)
            except TooDeep:
                if required:
                    raise
                continue
            self.jumps[end].append(after)
            if none_yet is not None:
                self.jumps[none_yet].append(begin)
            self.jumps[self.text(some, ", ")].append(begin)
            if required:
                none_yet = None
            else:
                self.jumps[some].append(after)
            some = after
        after = self.state()
        self.jumps[some].append(after)
        if none_yet is not None:
            self.jumps[none_yet].append(after)
        return self.text(after, "}")

    # Schemas

    def value(self, at: int, schema: object) -> int:
        if schema is True:
            return self.anything(at)
        if not isinstance(schema, dict):
            raise Unsupported("a part of the schema allows nothing")
        rest = {k: v for k, v in schema.items() if k in RESTRICTING}
        if not rest:
            return self.anything(at)
        if "$ref" in rest:
            return self.reference(at, rest)
        if "allOf" in rest:
            return self.value(at, merged([*rest.pop("allOf"), rest]))
        if "oneOf" in rest:
            ways = rest.pop("oneOf")
            if "anyOf" in rest:
                raise Unsupported("anyOf next to oneOf")
            return self.any_value(at, exclusive([merged([w, rest]) for w in ways], self.root))
        if "enum" in rest or "const" in rest:
            return self.choices(at, rest)
        if "anyOf" in rest:
            branches = [merged([b, rest]) for b in rest.pop("anyOf")]
            return self.any_value(at, branches)

        kinds = rest.pop("type", None) or implied_types(rest)
        kinds = [kinds] if isinstance(kinds, str) else kinds
        makers = {
            "string": self.string_schema,
            "integer": self.integer_schema,
            "number": self.number_schema,
            "object": self.object_schema,
            "array": self.array_schema,
            "boolean": lambda at, _: self.either(
                at, [lambda at: self.text(at, "true"), lambda at: self.text(at, "false")]
            ),
            "null": lambda at, _: self.text(at, "null"),
        }
        unknown = set(rest) - set().union(*KEYWORDS.values())
        if unknown or not set(kinds) <= set(makers):
            raise Unsupported(", ".join(sorted(unknown)) or f"type {kinds}")
        if len(kinds) == 1:
            return makers[kinds[0]](at, rest)
        return self.either(at, [lambda at, k=k: makers[k](at, rest) for k in kinds])

    def any_value(self, at: int, schemas: list[dict]) -> int:
        after, fitting = self.state(), 0
        for schema in schemas:
            begin = self.state()
            try:
                self.jumps[self.value(begin, schema)].append(after)
            except TooDeep:
                continue
            self.jumps[at].append(begin)
            fitting += 1
        if not fitting:
            raise TooDeep("a schema that always contains itself")
        return after

    def reference(self, at: int, schema: dict) -> int:
        name = schema.pop("$ref")
        if self.open_refs.count(name) >= REF_DEPTH:
            raise TooDeep("a schema that always contains itself")
        found = target(name, self.root)
        self.open_refs.append(name)
        try:
            return self.value(at, merged([found, schema]) if schema else found)
        finally:
            self.open_refs.pop()

    def choices(self, at: int, schema: dict) -> int:
        values = schema.pop("enum", None)
        if "const" in schema:
            const = schema.pop("const")
            if values is not None and const not in values:
                raise Unsupported("const is not in enum")
            values = [const]
        kinds = schema.pop("type", None)
        if schema:
            raise Unsupported(f"enum next to {', '.join(sorted(schema))}")
        if kinds is not None:
            kinds = [kinds] if isinstance(kinds, str) else kinds
            values = [v for v in values if any(has_type(v, kind) for kind in kinds)]
        if not values:
            raise Unsupported("an enum without a valid value")
        return self.either(at, [lambda at, v=v: self.text(at, json_text(v)) for v in values])

    def string_schema(self, at: int, schema: dict) -> int:
        low, high = count(schema, "minLength") or 0, count(schema, "maxLength")
        if high is not None and self.longest is not None:
            high = min(high, max(low, self.longest))
        pattern, name = schema.get("pattern"), schema.get("format")
        if name in patterns.REFUSED_FORMATS or (pattern is not None and name in patterns.FORMATS):
            raise Unsupported(f"format {name}")
        pattern = patterns.FORMATS.get(name, pattern)
        if pattern is None:
            return self.string(at, low, high)
        at, inside = self.text(at, '"'), lambda b, at: patterns.matching(b, at, pattern)
        shortest, longest = patterns.lengths(pattern)
        if shortest < low or (high is not None and (longest is None or longest > high)):
            return self.text(self.counted(at, inside, low, high), '"')
        return self.text(inside(self, at), '"')

    def counted(
        self, at: int, inside: Callable[[Builder, int], int], low: int, high: int | None
    ) -> int:
        """The inside of a string, limited to a number of characters.

        Its own automaton runs next to a counter, so a state here is a pair of the two.
        """
        part = Builder(self.root)
        start = part.state()
        table, distance = determinize(part, start, inside(part, start))
        most = low if high is None else high  # from there on, counting makes no difference
        after = self.state()
        places = {(1, 0, False): at}  # state, characters, whether the last byte was a backslash
        todo = list(places)
        while todo:
            state, characters, escaped = place = todo.pop()
            if distance[state] == 0 and characters >= low:
                self.jumps[places[place]].append(after)
            steps: dict[tuple[int, int, bool], int] = {}
            for byte in np.nonzero(table[state])[0].tolist():
                begins = not escaped and not 0x80 <= byte < 0xC0
                if begins and characters == most and high is not None:
                    continue
                count = min(characters + begins, most)
                step = int(table[state, byte]), count, not escaped and byte == ord("\\")
                steps[step] = steps.get(step, 0) | 1 << byte
            for step, allowed in steps.items():
                if step not in places:
                    places[step] = self.state()
                    todo.append(step)
                self.edges[places[place]].append((allowed, places[step]))
        return after

    def integer_schema(self, at: int, schema: dict) -> int:
        low, high = limits(schema)
        if low is None and high is None:
            return self.integer(at)
        return patterns.integers_between(self, at, low, high, lambda at: at)

    def number_schema(self, at: int, schema: dict) -> int:
        """With limits, a whole number between them, or one with decimals that stays between."""
        if not {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"} & set(schema):
            return self.number(at)
        if {"exclusiveMinimum", "exclusiveMaximum"} & set(schema):
            raise Unsupported("an exclusive limit of a number")
        low, high = limits(schema)

        def decimals(at: int) -> int:
            return self.repeat(self.text(at, "."), lambda at: self.read(at, DIGIT), low=1)

        ways = [lambda at: patterns.integers_between(self, at, low, high, lambda at: at)]
        if high is None or high >= 1:  # 3.7 needs a maximum of 4
            begin, end = max(low or 0, 0), None if high is None else high - 1
            if end is None or begin <= end:
                ways.append(lambda at: patterns.integers_between(self, at, begin, end, decimals))
        if (low is None or low <= -1) and (high is None or high >= 0):  # -3.7 needs a -4
            size = None if low is None else -low - 1

            def negative(at: int) -> int:
                return patterns.integers_between(self, self.text(at, "-"), 0, size, decimals)

            ways.append(negative)
        return self.either(at, ways)

    def array_schema(self, at: int, schema: dict) -> int:
        item = schema.get("items", True)
        if isinstance(item, list):
            raise Unsupported("items as a list")
        low, high = count(schema, "minItems") or 0, count(schema, "maxItems")
        try:
            return self.array(at, lambda at: self.value(at, item), low, high)
        except TooDeep:
            if low:
                raise
            return self.text(at, "[]")

    def object_schema(self, at: int, schema: dict) -> int:
        named, required = schema.get("properties", {}), schema.get("required", [])
        others = schema.get("additionalProperties", True)
        low, high = count(schema, "minProperties") or 0, count(schema, "maxProperties")
        if special := schema.get("patternProperties"):
            # Other keys are never written, so these patterns matter only for the named ones.
            if any(patterns.found(p, key) for p in special for key in {*named, *required}):
                raise Unsupported("patternProperties for a named property")
            if not named and not required:
                if len(special) > 1 or low > 1:
                    raise Unsupported("several patternProperties")
                ((pattern, value),) = special.items()

                def entry(at: int) -> int:
                    at = self.text(patterns.matching(self, self.text(at, '"'), pattern), '"')
                    return self.value(self.text(at, ": "), value)

                return self.text(self.listed(self.text(at, "{"), entry, low, high), "}")
        if not named and not required:
            if others is False:
                return self.text(at, "{}")
            if low > 1:  # a key could be written twice and count once
                raise Unsupported("minProperties")
            return self.mapping(at, lambda at: self.value(at, others), low, high)
        if low > len(required) or (high is not None and high < len({*named, *required})):
            raise Unsupported("minProperties or maxProperties next to named ones")
        if others is False and set(required) - set(named):
            raise Unsupported("a required property that is not allowed")
        fields = [(key, value, key in required) for key, value in named.items()]
        fields += [(key, others, True) for key in required if key not in named]
        return self.fields(at, fields)


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


class Grammar:
    """An automaton that is in exactly one state. State 0 is the dead end, and 1 is the start."""

    def __init__(self, schema: object, around: tuple[bytes, bytes] | None = None) -> None:
        """`around` comes before and after the value. Then there may be several, one per line."""
        for longest in LENGTHS:
            try:
                builder = Builder(schema, longest)
                start = builder.state()
                begin = builder.data(start, around[0]) if around else start
                final = builder.value(begin, schema)
                if around:
                    final = builder.data(final, around[1])
                    builder.jumps[builder.data(final, b"\n")].append(start)
                self.table, self.distance = determinize(builder, start, final)
                break
            except RecursionError as error:
                raise Unsupported("a schema that nests too deeply") from error
            except TooLarge:
                if longest == LENGTHS[-1] or '"maxLength"' not in json.dumps(schema):
                    raise
        self.accepting = self.distance == 0

    @classmethod
    def of_texts(cls, texts: Sequence[str]) -> Grammar:
        """One of these, as it is and without quotes."""
        grammar, builder = cls.__new__(cls), Builder(None)
        start = builder.state()
        ways = [lambda at, text=text: builder.text(at, text) for text in texts]
        grammar.table, grammar.distance = determinize(builder, start, builder.either(start, ways))
        grammar.accepting = grammar.distance == 0
        return grammar

    def walk(self, state: int, data: bytes) -> int:
        for byte in data:
            state = int(self.table[state, byte])
        return state

    def random_text(self, rng: random.Random, wander: int) -> bytes:
        """Random bytes that are allowed, `wander` of them at most, and then the shortest end."""
        state, out = 1, bytearray()
        while True:
            (following,) = np.nonzero(self.table[state])
            done = len(out) >= wander
            if self.accepting[state] and (done or len(following) == 0):
                return bytes(out)
            if done:
                byte = min(following, key=lambda b: self.distance[self.table[state, b]])
            else:  # end strings more often than one time in a hundred
                ends = ord('"') in following and rng.random() < 0.3
                byte = ord('"') if ends else rng.choice(following)
            out.append(byte)
            state = int(self.table[state, byte])

    def forced(self, state: int) -> bytes:
        """The text that must come next, up to the first choice."""
        out = bytearray()
        while not self.accepting[state]:
            (following,) = np.nonzero(self.table[state])
            if len(following) != 1:
                break
            out.append(following[0])
            state = int(self.table[state, following[0]])
        return bytes(out)


def determinize(builder: Builder, start: int, final: int) -> tuple[np.ndarray, np.ndarray]:
    """The usual subset construction: a new state for each set of states reached together.

    Also returns the fewest bytes from each state to an end.
    """

    def closure(states: Iterable[int]) -> frozenset[int]:
        found, todo = set(states), list(states)
        while todo:
            for other in builder.jumps[todo.pop()]:
                if other not in found:
                    found.add(other)
                    todo.append(other)
        return frozenset(found)

    everything = (1 << 256) - 1
    ids = {frozenset(): 0, closure([start]): 1}
    todo, rows = [closure([start])], [np.zeros(256, dtype=np.int32)] * 2
    before: list[list[int]] = [[], []]  # the states that lead to each state
    while todo:
        current = todo.pop()
        # Bytes that lead to the same set of states are handled together.
        groups: dict[int, frozenset[int]] = {everything: frozenset()}
        for state in current:
            for allowed, after in builder.edges[state]:
                split = {}
                for data, targets in groups.items():
                    if inside := data & allowed:
                        split[inside] = targets | {after}
                    if outside := data & ~allowed:
                        split[outside] = targets
                groups = split
        row = np.zeros(256, dtype=np.int32)
        for data, targets in groups.items():
            if targets:
                reached = closure(targets)
                if reached not in ids:
                    if len(ids) >= MAX_STATES:
                        raise TooLarge("the schema is too large")
                    ids[reached] = len(ids)
                    rows.append(row)
                    before.append([])
                    todo.append(reached)
                bits = np.frombuffer(data.to_bytes(32, "little"), dtype=np.uint8)
                row[np.unpackbits(bits, bitorder="little").astype(bool)] = ids[reached]
                before[ids[reached]].append(ids[current])
        rows[ids[current]] = row
    # Walk back from the ends. What this never reaches could only get the model stuck.
    distance = np.array([0 if final in states else DEAD for states in ids])
    queue = deque(np.nonzero(distance == 0)[0].tolist())
    while queue:
        after = queue.popleft()
        for state in before[after]:
            if distance[state] == DEAD:
                distance[state] = distance[after] + 1
                queue.append(state)
    if distance[1] == DEAD:
        raise Unsupported("a schema that no value fits")
    table = np.stack(rows)
    return np.where(distance[table] < DEAD, table, 0), distance
