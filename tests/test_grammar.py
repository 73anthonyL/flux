"""Schemas become automata. Each part is compared with something that works in another way."""

import itertools
import json
import random
import re
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_model import TINY, engine, hf_model

from flux.constrain import AT_ONCE, Guide, Rules, Vocabulary, allowed
from flux.grammar import DEAD, Grammar
from flux.model import Model
from flux.patterns import Unsupported
from flux.scheduler import Request
from flux.schemas import misses
from flux.speculation import guess

DEVICES = ["cpu"]
DEVICES += ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()
PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 5},
        "age": {"type": "integer", "minimum": 0, "maximum": 130},
        "tags": {"type": "array", "items": {"enum": ["a", 'b"c', "é"]}, "maxItems": 2},
    },
    "required": ["name", "tags"],
}
TREE = {
    "$ref": "#/$defs/node",
    "$defs": {
        "node": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]},
                "children": {"type": "array", "items": {"$ref": "#/$defs/node"}},
            },
            "required": ["value"],
            "additionalProperties": False,
        }
    },
}
INT = {"type": "integer"}


def obj(properties: dict, *required: str) -> dict:
    return {"type": "object", "properties": properties, "required": [*required]}


SCHEMAS = [
    {"oneOf": [obj({"a": INT}, "a"), obj({"b": INT}, "b")]},
    {"oneOf": [obj({"kind": {"const": k}, "x": INT}, "kind") for k in ("p", "q", "r")]},
    {"oneOf": [obj({"a": INT, "b": INT}, "a"), obj({"a": INT, "b": INT}, "b")]},
    obj({"a": INT, "b": INT, "c": INT}) | {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
    {"oneOf": [obj({"a": INT}, "a") | {"additionalProperties": False}, obj({"b": INT}, "b", "a")]},
    {
        "oneOf": [obj({"k": {"$ref": "#/$defs/p"}}, "k"), obj({"k": {"enum": [2, 3]}}, "k")],
        "$defs": {"p": {"const": 1}},
    },
    {"oneOf": [{"type": "array", "items": INT}, {"minLength": 1, "type": "string"}, INT]},
    PERSON,
    TREE,
    {
        "$ref": "#/$defs/list",
        "$defs": {
            "list": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"a": {"type": "null"}, "b": {"$ref": "#/$defs/list"}},
                    "required": ["a", "b"],
                },
            }
        },
    },
    {},
    {"type": "object"},
    {"type": ["integer", "null", "boolean"]},
    {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 4},
    {"type": "number", "minimum": -2, "maximum": 1},
    {"type": "number", "minimum": 3},
    {"type": "number", "maximum": -1},
    {"type": "object", "additionalProperties": {"type": "integer"}, "maxProperties": 2},
    {"type": "object", "patternProperties": {"^x-[a-z]{1,3}$": {"type": "boolean"}}},
    {"type": "object", "properties": {"a": {"type": "null"}}, "required": ["b"]},
    {"oneOf": [{"type": "string", "pattern": "^[A-Z]{2}[0-9]+$"}, {"type": "integer"}]},
    {"allOf": [{"properties": {"a": {"const": 1}}, "required": ["a"]}, {"type": "object"}]},
    {"type": "string", "format": "date-time"},
    {"type": "string", "format": "email"},
    {"type": "string", "format": "uri"},
    {"type": "string", "format": "uuid"},
    {"type": "string", "format": "ipv4"},
]


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda s: json.dumps(s)[:40])
def test_everything_the_automaton_writes_matches_the_schema(schema):
    jsonschema = pytest.importorskip("jsonschema")
    kind = jsonschema.Draft202012Validator
    validator = kind(schema, format_checker=kind.FORMAT_CHECKER)
    grammar, rng = Grammar(schema), random.Random(0)
    for i in range(60):
        validator.validate(json.loads(grammar.random_text(rng, wander=i * 4)))


def test_proofs_that_two_schemas_share_no_value():
    a, b = obj({"a": INT}, "a"), obj({"b": INT}, "b")
    text = {"type": ["object", "string"]}
    assert misses(a, b, {}) and misses(b, a, {})
    assert misses(a, {"type": "array"}, {})
    assert not misses({"type": "object"}, a, {})  # it may be written with any names
    assert not misses(a, {"type": "object"}, {})
    assert not misses(a | text, b | text, {})  # both allow the same strings
    assert not misses({"type": "integer"}, {"type": "number"}, {})


def random_schema(rng: random.Random, depth: int = 0) -> dict:
    """Small schemas that often overlap, out of the parts whose combination is easy to get wrong."""
    simple = [
        {"type": "integer"}, {"type": "number"}, {"const": 1}, {"enum": [1, "a"]}, {"enum": [2]},
        {"type": "string"}, {"minLength": 1}, {"type": ["string", "integer"]},
        {"$ref": "#/$defs/one"}, {"$ref": "#/$defs/object"},
    ]  # fmt: skip
    if rng.random() < 0.04:  # slow to compile
        return rng.choice([{}, {"type": "object"}])
    if depth > 1 or rng.random() < 0.3:
        return rng.choice(simple)
    parts = [random_schema(rng, depth + 1) for _ in range(2)]
    if rng.random() < 0.6:
        return {rng.choice(["oneOf", "oneOf", "anyOf", "allOf"]): parts}
    keys = rng.choice(["ab", "ba", "a", "b", "ac"])
    schema: dict = {"properties": dict(zip(keys, parts, strict=False))}
    if rng.random() < 0.8:
        schema["type"] = "object"
    if rng.random() < 0.8:
        schema["required"] = rng.sample("abc", rng.randint(0, 2))
    if rng.random() < 0.3:
        schema["additionalProperties"] = rng.choice([False, {"type": "integer"}])
    if depth == 0 and rng.random() < 0.3:
        schema["oneOf"] = [{"required": [rng.choice("abc")]}, {"required": [rng.choice("abc")]}]
    return schema


def test_random_schemas_are_never_broken():
    jsonschema = pytest.importorskip("jsonschema")
    rng, supported, alternatives = random.Random(0), 0, 0
    one = {"const": 1}
    defs = {"one": one, "object": {"type": "object", "properties": {"a": one}, "required": ["a"]}}
    for _ in range(1500):
        schema = random_schema(rng) | {"$defs": defs}
        try:
            grammar = Grammar(schema)
        except Unsupported:
            continue
        supported += 1
        alternatives += "oneOf" in json.dumps(schema)
        validator = jsonschema.Draft202012Validator(schema)
        for wander in (0, 5, 10, 20, 40):
            text = grammar.random_text(rng, wander)
            assert validator.is_valid(json.loads(text)), (schema, text)
    assert supported > 700 and alternatives > 120


def accepts(schema: object, text: str) -> bool:
    grammar = Grammar(schema)
    return bool(grammar.accepting[grammar.walk(1, text.encode())])


@pytest.mark.parametrize(
    "schema, right, wrong",
    [
        (
            PERSON,
            ['{"name": "Zoë", "tags": []}', '{"name": "\\"", "age": 130, "tags": ["b\\"c", "é"]}'],
            [
                '{"name": "", "tags": []}',
                '{"name": "abcdef", "tags": []}',
                '{"name": "a"}',
                '{"tags": [], "name": "a"}',
                '{"name": "a", "age": 131, "tags": []}',
                '{"name": "a", "tags": ["a", "a", "a"]}',
                '{"name": "a", "tags": [],}',
            ],
        ),
        (
            {"type": "object", "properties": {"a": {}, "b": {}}},
            ["{}", '{"a": 1}', '{"b": [{"x": null}]}', '{"a": "", "b": -1.5e+3}'],
            ['{, "b": 1}', '{"a": 1 "b": 2}', '{"a": 01}', '{"a": .5}', '{"c": 1}', '{"a": nul}'],
        ),
        (TREE, ['{"value": 1, "next": {"value": 2, "next": null}}'], ['{"next": null}']),
        ({"type": "integer"}, ["0", "-7", "120"], ["01", "-", "1.0", "+1", ""]),
        ({"type": "string"}, ['"\\n"', '"日本"', '"😀"'], ['"\n"', '"\\x"', '"', "a", '"a" ']),
    ],
    ids=["person", "optional", "recursive", "integer", "string"],
)
def test_what_is_accepted(schema, right, wrong):
    assert [t for t in right if not accepts(schema, t)] == []
    assert [t for t in wrong if accepts(schema, t)] == []


def is_one_character(data: bytes) -> bool:
    try:
        return len(data.decode()) == 1
    except UnicodeDecodeError:
        return False


def test_strings_are_always_valid_utf8():
    table = Grammar({"type": "string"}).table
    inside = table[1, ord('"')]
    for first in range(0x80, 0x100):
        for second in range(0x80, 0x100):
            data = bytes([first, second])
            # Is this the start of some character? Then one of these endings completes it.
            endings = (b"", b"\x80", b"\x80\x80")
            real = any(is_one_character(data + e) for e in endings)
            assert bool(table[table[inside, first], second]) == real, data


def test_integer_limits_allow_exactly_the_numbers_between_them():
    bounds = [None, -120, -100, -99, -10, -9, -1, 0, 1, 7, 10, 19, 99, 100, 105]
    for low in bounds:
        for high in bounds:
            if low is not None and high is not None and low > high:
                continue
            limits = {"minimum": low, "maximum": high}
            schema = {"type": "integer"} | {k: v for k, v in limits.items() if v is not None}
            grammar = Grammar(schema)
            for n in range(-1100, 1101):
                expected = (low is None or n >= low) and (high is None or n <= high)
                state = grammar.walk(1, str(n).encode())
                assert bool(grammar.accepting[state]) == expected, (schema, n)


def test_a_very_long_string_is_written_shorter():
    grammar = Grammar(obj({"a": {"type": "string", "maxLength": 100_000}}, "a"))
    start = grammar.walk(1, b'{"a": "')
    assert grammar.walk(start, b"x" * 1000 + b'"}') > 0
    assert grammar.walk(start, b"x" * 1001) == 0


def test_a_very_long_string_is_never_shorter_than_allowed():
    grammar = Grammar({"type": "string", "minLength": 1500, "maxLength": 100_000})
    assert grammar.accepting[grammar.walk(1, b'"' + b"x" * 1500 + b'"')]
    assert not grammar.walk(1, b'"' + b"x" * 1499 + b'"')


def test_exclusive_limits():
    schema = {"type": "integer", "exclusiveMinimum": 3, "exclusiveMaximum": 6}
    assert [n for n in range(10) if accepts(schema, str(n))] == [4, 5]


@pytest.mark.parametrize(
    "pattern",
    [
        "^ab?c*$", "b", "^a", "c$", "^(a|bc)+$", "(^a$)|(^bc)", "^[^ab]$", "^[a-b]{2,3}$", "^.b$",
        "a|^b$", r"^\w\d?$", r"^\"$", r"^\\a$", "^[a\"]+$", r"^\W$", "^(?:a|b)c$", "^$",
        "^[а-я]+$", "^[^а-я]$",
    ],
)  # fmt: skip
def test_patterns_agree_with_re(pattern):
    grammar = Grammar({"type": "string", "pattern": pattern})
    rng, alphabet = random.Random(1), 'abc1 "\\é_д'
    texts = [
        "",
        *alphabet,
        *("".join(rng.choices(alphabet, k=rng.randint(2, 4))) for _ in range(999)),
    ]
    for text in texts:
        found = grammar.accepting[grammar.walk(1, json.dumps(text, ensure_ascii=False).encode())]
        if found:
            assert re.search(pattern, text), text
        elif text.isascii():  # beyond ASCII, less may be allowed
            assert not re.search(pattern, text), text


@pytest.mark.parametrize("low, high", [(0, 3), (2, 4), (3, None), (0, 0), (1, 1)])
@pytest.mark.parametrize("pattern", ["^a+$", "b", '^[a"]*$', r"^\\?.*c$", "^(ab)*$", "^[^a]*$"])
def test_patterns_next_to_a_length(pattern, low, high):
    schema = {"type": "string", "pattern": pattern, "minLength": low}
    schema |= {} if high is None else {"maxLength": high}
    try:
        grammar = Grammar(schema)
    except Unsupported:
        grammar = None
    fits = 0
    for size in range(6):
        for text in map("".join, itertools.product('ab"\\é', repeat=size)):
            expected = bool(re.search(pattern, text)) and size >= low
            expected &= high is None or size <= high
            fits += expected
            if grammar:
                written = json.dumps(text, ensure_ascii=False).encode()
                assert bool(grammar.accepting[grammar.walk(1, written)]) == expected, text
    assert grammar or not fits


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array", "uniqueItems": True},
        {"type": "number", "multipleOf": 3},
        {"not": {"type": "string"}},
        {"type": "object", "properties": {"a": {"if": {}, "then": {}}}},
        {"oneOf": [{"type": "integer"}, {"type": "number"}]},
        {"type": "string", "pattern": "^a{5}$", "maxLength": 3},
        {"type": "string", "pattern": "(?=a)b"},
        {"type": "string", "format": "duration"},
        {"$ref": "https://example.com/schema"},
        {"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/a"}}},
        {"type": "object", "properties": {"ab": {}}, "patternProperties": {"^a": {"type": "null"}}},
        {"type": "object", "required": ["a"], "additionalProperties": False},
        {"allOf": [{"properties": {"a": {}}}, {"properties": {}, "additionalProperties": False}]},
        {"type": "string", "minLength": 100_000},
        {"anyOf": [{"type": "string"}], "oneOf": [{"type": "string"}]},
        # All of these alternatives allow a value that fits the other one too.
        {"oneOf": [obj({"a": INT}), obj({"b": INT})]},
        {"oneOf": [obj({"a": INT}, "a"), obj({"a": {"type": "number"}}, "a")]},
        {"oneOf": [obj({"a": INT}, "a"), obj({}, "a")]},
        {"oneOf": [obj({"a": INT, "b": INT}, "a"), obj({"a": INT, "b": INT}, "b", "a")]},
        {"oneOf": [{"type": "object"}, obj({"a": INT}, "a")]},
        {"oneOf": [{"enum": [1, "a"]}, {"enum": ["a", 2]}]},
        {"oneOf": [{"type": "string"}, {"minLength": 3}]},
        {"type": "integer", "minimum": 2, "maximum": 1},
        {"enum": []},
        False,
    ],
    ids=lambda s: json.dumps(s)[:50],
)
def test_what_cannot_be_guaranteed_is_refused(schema):
    with pytest.raises(Unsupported):
        Grammar(schema)


def test_one_of_a_few_texts():
    texts = [" Bear", " Bearish", "é", '"x"\n', " Bull"]
    grammar, rng = Grammar.of_texts(texts), random.Random(0)
    written = {grammar.random_text(rng, wander).decode() for wander in range(9) for _ in range(40)}
    assert written == set(texts)
    assert grammar.forced(1) == b"" and grammar.forced(grammar.walk(1, b" Bu")) == b"ll"
    for wrong in ("Bear", " Bea", " Bearishly", ""):
        assert not grammar.accepting[grammar.walk(1, wrong.encode())]


def test_text_without_a_choice_is_known_in_advance():
    grammar = Grammar(PERSON)
    assert grammar.forced(1) == b'{"name": "'
    assert grammar.forced(grammar.walk(1, b'{"name": "ab')) == b""
    assert grammar.forced(grammar.walk(1, b'{"name": "ab", "a')) == b'ge": '
    assert grammar.forced(grammar.walk(1, b'{"name": "abcde')) == b'", "'
    assert grammar.forced(grammar.walk(1, b'{"name": "a", "tags": []}')) == b""
    either = Grammar({"enum": [1, 12]})
    assert either.forced(1) == b"1"
    assert either.forced(either.walk(1, b"1")) == b""  # it may end here


def vocabulary(size: int = 700, device: str = "cpu") -> Vocabulary:
    """All single bytes, some longer tokens, one that is too long, and special ones at the end."""
    rng = random.Random(0)
    pieces = ['{"', '": ', '", "', "name", "tags", "ag", 'e": 1', "[]", "]}", "null", "é", " "]
    tokens: list[bytes | None] = [bytes([b]) for b in range(256)] + [p.encode() for p in pieces]
    while len(tokens) < size - 4:
        tokens.append("".join(rng.choices(pieces, k=rng.randint(2, 3))).encode())
    tokens += [b"a" * 32 + b"\n", None, None, None]

    def encode(text: str) -> list[int]:
        words = [w.encode() for w in re.findall(r'\{"|": |", "|[a-z]+|.', text)]
        return [i for w in words for i in ([tokens.index(w)] if w in tokens else w)]

    return Vocabulary(tokens, [size - 1], encode, torch.device(device))


def mask(rules: Rules, state: int, room: int) -> torch.Tensor:
    return allowed([(rules, state, room)])[0]


@pytest.mark.parametrize("schema", [PERSON, {"type": "string"}], ids=["person", "string"])
@pytest.mark.parametrize("device", DEVICES)
def test_masks_agree_with_reading_every_token(schema, device):
    rules = Rules(Grammar(schema), vocabulary(device=device))
    states = range(1, len(rules.grammar.table))
    states = random.Random(0).sample(states, min(25, len(states)))
    for state in [1, *np.nonzero(rules.grammar.accepting)[0].tolist(), *states]:
        expected = [bool(t) and rules.grammar.walk(state, t) > 0 for t in rules.vocabulary.tokens]
        expected[-1] = bool(rules.grammar.accepting[state])  # the stop token
        assert mask(rules, state, room=10_000).tolist() == expected


@pytest.mark.parametrize("schema", SCHEMAS, ids=lambda s: json.dumps(s)[:40])
def test_no_path_leads_to_where_no_end_can_be_reached(schema):
    grammar = Grammar(schema)
    assert (grammar.distance[grammar.table[grammar.table > 0]] < DEAD).all()


def test_many_places_of_several_grammars_at_once():
    words, rng = vocabulary(), random.Random(0)
    several = [Rules(Grammar(schema), words) for schema in (PERSON, TREE, {"type": "string"})]
    places: list = [None]
    for _ in range(3 * AT_ONCE):
        rules = rng.choice(several)
        places.append((rules, rng.randrange(1, len(rules.grammar.table)), rng.randrange(1, 60)))
    places.append(None)
    together = allowed(places)
    for place, row in zip(places, together, strict=True):
        for rules in several:
            rules.missing.clear()
        assert row.all() if place is None else torch.equal(row, allowed([place])[0])


def test_only_the_latest_states_are_kept(monkeypatch):
    monkeypatch.setattr(Rules, "KEEP", 3)
    words = vocabulary()
    rules, fresh = Rules(Grammar(PERSON), words), Rules(Grammar(PERSON), words)
    for state in [1, 2, 3, 4, 5, 1, 2]:
        assert torch.equal(mask(rules, state, 99), mask(fresh, state, 99))
        fresh.missing.clear()
        assert len(rules.missing) <= 3


def test_the_distance_to_the_end_is_the_shortest_one():
    grammar = Grammar(PERSON)
    assert grammar.distance[1] == len('{"name": "a", "tags": []}')
    for state in range(1, len(grammar.table)):
        following = grammar.table[state][grammar.table[state] > 0]
        if not grammar.accepting[state]:
            assert grammar.distance[state] == grammar.distance[following].min() + 1


def test_tokens_that_leave_no_room_for_the_rest_are_ruled_out():
    words = vocabulary()
    rules = Rules(Grammar({"enum": ["ab", "abcdef"]}), words)
    state = rules.grammar.walk(1, b'"ab')
    quote, c = ord('"'), ord("c")
    assert mask(rules, state, room=1).nonzero().flatten().tolist() == [quote]
    assert mask(rules, state, room=4).nonzero().flatten().tolist() == [quote]
    assert mask(rules, state, room=5).nonzero().flatten().tolist() == [quote, c]  # c, d, e, f, "
    assert mask(rules, 1, room=2)[quote]  # nothing fits, so this limit is ignored


def test_guesses_never_break_the_rules():
    words = vocabulary()

    def guesses(schema: object, output: list[int], prompt: Sequence[int] = (0,)) -> bytes:
        guide = Guide(Rules(Grammar(schema), words), len(prompt))
        request = Request(0, [*prompt], 50, guide=guide)
        request.tokens.extend(output)
        return b"".join(words.tokens[t] or b"<stop>" for t in guess(request, 6))

    assert guesses({"const": "abcé!"}, []) == b'"abc\xc3\xa9!'
    # Half a character is written. What must follow is no text by itself, so nothing is guessed.
    assert guesses({"const": "é!"}, [*b'"\xc3']) == b""
    # The prompt repeats, but only the start of the repetition fits.
    assert guesses({"type": "string", "maxLength": 5}, [*b'"abc'], b'xabcdef"') == b"de"
    # Nothing may follow a stop token, so it is not guessed either.
    assert guesses({"type": "integer"}, [*b"123"], [*b"0123", 699, 7]) == b""


@pytest.fixture(scope="module")
def model():
    config = replace(TINY, vocab_size=700)
    return Model(config, dict(hf_model(config).state_dict()))


@pytest.mark.parametrize("num_blocks", [400, 60])
def test_outputs_match_their_schema_with_and_without_guessing(model, num_blocks):
    """An untrained model, sampled at a high temperature, would never write JSON by itself."""
    jsonschema = pytest.importorskip("jsonschema")
    words = vocabulary()
    rules = [Rules(Grammar(s), words) for s in (PERSON, TREE)]
    runs = []
    for draft_tokens in (0, 6):
        requests = []
        for i in range(16):
            prompt = [(7 * i + j) % 256 for j in range(5 + i)]
            guide = Guide(rules[i % 4], len(prompt)) if i % 4 < 2 else None  # half are free
            settings = {"temperature": 1.5 * (i % 3), "seed": i, "stop_tokens": frozenset([699])}
            requests.append(Request(i, prompt, 40, guide=guide, **settings))
        e = engine(
            model, num_blocks, draft_tokens=draft_tokens, max_step_tokens=64, admission_reserve=0
        )
        runs.append(e.run(requests))
    plain, guessing = ({r.id: r.output for r in run.requests} for run in runs)
    assert plain == guessing
    assert sum(r.accepted_tokens for r in runs[1].requests if r.guide) > 20
    if num_blocks == 60:
        assert runs[0].preemptions > 0
    stopped = 0
    for r in runs[0].requests:
        if r.guide:
            text = b"".join(words.tokens[t] or b"" for t in r.output)
            jsonschema.validate(json.loads(text), (PERSON, TREE)[r.id % 4])
            stopped += r.output[-1] == 699
    assert 0 < stopped < 8  # the others were completed just before their limit


def test_a_limit_that_is_too_low_is_no_error(model):
    rules = Rules(Grammar(PERSON), vocabulary())
    requests = [
        Request(i, [1], n, guide=Guide(rules, 1), temperature=1.0, stop_tokens=frozenset([699]))
        for i, n in enumerate([1, 3, 24, 25])
    ]
    engine(model, draft_tokens=4).run(requests)
    assert [len(r.output) for r in requests][:2] == [1, 3]
    last = b"".join(rules.vocabulary.tokens[t] or b"" for t in requests[3].output)
    assert list(json.loads(last)) == ["name", "tags"]


def test_free_requests_do_not_notice_guided_ones_in_their_batch(model):
    rules = Rules(Grammar(PERSON), vocabulary())
    free = [Request(i, [i + 1] * 9, 20) for i in range(4)]
    alone = {r.id: r.output for r in engine(model).run(free).requests}
    mixed = [Request(i, [i + 1] * 9, 20) for i in range(4)]
    mixed += [Request(i, [i + 1] * 9, 20, guide=Guide(rules, 9)) for i in range(4, 8)]
    together = {r.id: r.output for r in engine(model).run(mixed).requests}
    assert {i: together[i] for i in range(4)} == alone


def test_overlapping_steps_refuse_a_schema(model):
    guide = Guide(Rules(Grammar(PERSON), vocabulary()), 1)
    with pytest.raises(ValueError, match="overlapping"):
        engine(model, overlap=True).scheduler.add(Request(0, [1], 5, guide=guide))
