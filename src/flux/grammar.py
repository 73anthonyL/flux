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
from itertools import accumulate
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from . import patterns
from .patterns import Unsupported

if TYPE_CHECKING:
    from tokenizers import Tokenizer

RESTRICTING = {
    "$dynamicRef", "$recursiveRef", "$ref", "additionalItems", "additionalProperties", "allOf",
    "anyOf", "const", "contains", "dependencies", "dependentRequired", "dependentSchemas",
    "else", "enum", "exclusiveMaximum", "exclusiveMinimum", "format", "if", "items",
    "maxContains", "maximum", "maxItems", "maxLength", "maxProperties", "minContains",
    "minimum", "minItems", "minLength", "minProperties", "multipleOf", "not", "oneOf",
    "pattern", "patternProperties", "prefixItems", "properties", "propertyNames", "required",
    "then", "type", "unevaluatedItems", "unevaluatedProperties", "uniqueItems",
}  # fmt: skip
"""The keywords that JSON Schema uses to restrict values. All others are notes for people."""

MAX_STATES = 20_000
ANY_DEPTH = 2
"""Where a schema allows any value, nesting stops here. Without a limit it would take a stack."""
REF_DEPTH = 3
"""How often a schema that contains itself may be opened inside itself."""


AT_ONCE = 32
"""States worked out together. Each takes a few MB on the way for Qwen2.5."""
DEAD = 32_767
"""The distance to the end from where no end can be reached. It fits 16 bits."""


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

    def __init__(self, root: object) -> None:
        self.root = root
        self.edges: list[list[tuple[int, int]]] = []  # state -> (bytes, next state)
        self.jumps: list[list[int]] = []  # state -> states reached without reading anything
        self.open_refs: list[str] = []

    def state(self) -> int:
        if len(self.edges) >= MAX_STATES:
            raise Unsupported("the schema is too large")
        self.edges.append([])
        self.jumps.append([])
        return len(self.edges) - 1

    def read(self, at: int, *steps: int) -> int:
        for allowed in steps:
            after = self.state()
            self.edges[at].append((allowed, after))
            at = after
        return at

    def text(self, at: int, text: str) -> int:
        return self.read(at, *(1 << b for b in text.encode()))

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
        quoted = [c for c in allowed if c in b'"\\']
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
            check_exclusive(rest["oneOf"])
            rest["anyOf"] = rest.pop("oneOf")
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
        if not isinstance(name, str) or not name.startswith("#"):
            raise Unsupported("$ref to another document")
        if self.open_refs.count(name) >= REF_DEPTH:
            raise TooDeep("a schema that always contains itself")
        target = self.root
        for part in name.removeprefix("#").split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                raise Unsupported(f"$ref to {name}, which does not exist")
            target = target[part]
        self.open_refs.append(name)
        try:
            return self.value(at, merged([target, schema]) if schema else target)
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
        pattern, name = schema.get("pattern"), schema.get("format")
        if name in patterns.REFUSED_FORMATS or (pattern is not None and name in patterns.FORMATS):
            raise Unsupported(f"format {name}")
        pattern = patterns.FORMATS.get(name, pattern)
        if pattern is None:
            return self.string(at, low, high)
        shortest, longest = patterns.lengths(pattern)
        if shortest < low or (high is not None and (longest is None or longest > high)):
            raise Unsupported("a pattern that does not respect the length next to it")
        return self.text(patterns.matching(self, self.text(at, '"'), pattern), '"')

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


KEYWORDS = {
    "string": {"minLength", "maxLength", "pattern", "format"},
    "array": {"items", "minItems", "maxItems", "additionalItems"},
    "object": {
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "minProperties",
        "maxProperties",
    },
    "number": {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
}


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def count(schema: dict, name: str) -> int | None:
    value = schema.get(name)
    if value is not None and (value != int(value) or value < 0):
        raise Unsupported(f"{name} {value}")
    return None if value is None else int(value)


def limits(schema: dict) -> tuple[int | None, int | None]:
    """The smallest and the largest integer allowed."""
    found = {}
    for name in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        value = schema.get(name)
        if value is not None and (isinstance(value, bool) or value != int(value)):
            raise Unsupported(f"{name} {value}")
        found[name] = value if value is None else int(value)
    lows = [found["minimum"], None if (x := found["exclusiveMinimum"]) is None else x + 1]
    highs = [found["maximum"], None if (x := found["exclusiveMaximum"]) is None else x - 1]
    low = max((x for x in lows if x is not None), default=None)
    high = min((x for x in highs if x is not None), default=None)
    if low is not None and high is not None and low > high:
        raise Unsupported("a minimum is above its maximum")
    return low, high


def merged(schemas: list[object]) -> dict:
    """One schema for all of `allOf`, if its parts do not interfere with each other."""
    result: dict = {}
    for schema in schemas:
        if schema is True:
            continue
        if not isinstance(schema, dict):
            raise Unsupported("a part of the schema allows nothing")
        for word, value in schema.items():
            if word not in RESTRICTING or result.get(word) == value:
                continue
            if word not in result:
                result[word] = value
            elif word == "required":
                result[word] = [*result[word], *value]
            elif word == "properties" and not set(value) & set(result[word]):
                result[word] = result[word] | value
            else:
                raise Unsupported(f"allOf with {word} twice")
    # It speaks about the properties next to it, so it must not see those of another part.
    owners = [s for s in schemas if s is not True and "additionalProperties" in s]
    if any(result.get("properties") != s.get("properties") for s in owners):
        raise Unsupported("additionalProperties in one part of a schema")
    return result


def check_exclusive(ways: list[object]) -> None:
    """oneOf forbids values that fit two of its parts. Parts of different types share none."""
    seen: set[str] = set()
    for way in ways:
        kinds = way.get("type") if isinstance(way, dict) else None
        if kinds is None and len(ways) > 1:
            raise Unsupported("oneOf with parts that may overlap")
        kinds = {kinds} if isinstance(kinds, str) else set(kinds or [])
        kinds = {"number" if kind == "integer" else kind for kind in kinds}
        if kinds & seen:
            raise Unsupported("oneOf with parts that may overlap")
        seen |= kinds


def implied_types(schema: dict) -> list[str]:
    """`properties` without `type: object` only restricts objects. Writing one is always valid."""
    kinds = [kind for kind, words in KEYWORDS.items() if words & set(schema)]
    if not kinds:
        raise Unsupported(", ".join(sorted(schema)) or "an empty schema")
    return kinds[:1]


def has_type(value: object, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    python = {"string": str, "boolean": bool, "null": type(None), "object": dict, "array": list}
    return kind in python and isinstance(value, python[kind])


class Grammar:
    """An automaton that is in exactly one state. State 0 is the dead end, and 1 is the start."""

    def __init__(self, schema: object) -> None:
        builder = Builder(schema)
        start = builder.state()
        final = builder.value(start, schema)
        self.table, self.distance = determinize(builder, start, final)
        self.accepting = self.distance == 0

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
                        raise Unsupported("the schema is too large")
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
    """The bytes of each token of a GPT-2 style tokenizer, and None for special ones.

    Such a tokenizer writes every byte as one printable character: itself if it is one, or else
    the next unused character from 256 on.
    """
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [b for b in range(256) if b not in printable]
    byte = {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(others)}
    result: list[bytes | None] = [None] * size
    special = {i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    for text, i in tokenizer.get_vocab(with_added_tokens=False).items():
        if i not in special:
            result[i] = bytes(byte[c] for c in text)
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
            forced = self.grammar.forced(state).decode(errors="ignore")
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


class Guide:
    """Follows the output of one request through the rules, which other requests may share."""

    def __init__(self, rules: Rules, prompt_tokens: int) -> None:
        self.rules, self.prompt_tokens = rules, prompt_tokens
        self.states = [1]  # after each token of the output so far

    def after(self, tokens: Sequence[int]) -> int:
        """The state after all tokens of the request."""
        for token in tokens[self.prompt_tokens + len(self.states) - 1 :]:
            self.states.append(self.rules.advance(self.states[-1], token))
        return self.states[-1]

    def places(self, tokens: Sequence[int], draft: Sequence[int], room: int) -> list[Place]:
        """Where the output is, and where it would be after each guess."""
        states = [self.after(tokens)]
        for token in draft:
            states.append(self.rules.advance(states[-1], token))
        return [(self.rules, state, room - i) for i, state in enumerate(states)]

    def propose(self, tokens: Sequence[int]) -> tuple[int, ...]:
        return self.rules.propose(self.after(tokens))

    def fitting(self, tokens: Sequence[int], draft: tuple[int, ...]) -> tuple[int, ...]:
        """The guesses before the first one that breaks the rules."""
        state = self.after(tokens)
        for i, token in enumerate(draft):
            state = self.rules.advance(state, token)
            if not state:
                return draft[:i]
        return draft
