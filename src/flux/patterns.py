"""Regular expressions, formats and number ranges, as parts of a JSON automaton.

`grammar.Builder` reads JSON strings, in which a quote is written as two characters. So a pattern
is first parsed by Python's own parser, and then built from the characters as JSON writes them.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from re import _constants as op
from re import _parser as parser

PRINTABLE = frozenset(range(0x20, 0x7F))
DIGITS = frozenset(b"0123456789")
WORD = DIGITS | frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
CATEGORIES = {  # ASCII only. JSON writes tabs and newlines as escapes, which are left out here.
    op.CATEGORY_DIGIT: DIGITS,
    op.CATEGORY_NOT_DIGIT: PRINTABLE - DIGITS,
    op.CATEGORY_WORD: WORD,
    op.CATEGORY_NOT_WORD: PRINTABLE - WORD,
    op.CATEGORY_SPACE: frozenset(b" "),
    op.CATEGORY_NOT_SPACE: PRINTABLE - frozenset(b" "),
}
MANY = 2_000  # characters listed one by one in a class like [À-ž]

DAY = (
    r"((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])"
    r"|(0[469]|11)-(0[1-9]|[12][0-9]|30)|02-(0[1-9]|1[0-9]|2[0-8]))"
)
DATE = r"(19|20)[0-9]{2}-" + DAY  # February 29 is left out, as most years do not have one
TIME = (
    r"([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,6})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
)
LABEL = r"[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?"
HOST = rf"{LABEL}(\.{LABEL}){{0,4}}\.[a-z]{{2,10}}"
BYTE = r"(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
FORMATS = {  # each a safe part of what the format allows
    "date": rf"^{DATE}$",
    "time": rf"^{TIME}$",
    "date-time": rf"^{DATE}T{TIME}$",
    "email": rf"^[A-Za-z0-9_+-]+(\.[A-Za-z0-9_+-]+){{0,4}}@{HOST}$",
    "hostname": rf"^{HOST}$",
    "ipv4": rf"^{BYTE}(\.{BYTE}){{3}}$",
    "uri": rf"^https?://{HOST}(/[A-Za-z0-9._~-]+)*/?(\?[A-Za-z0-9._~=&-]+)?(#[A-Za-z0-9._~-]+)?$",
    "uuid": r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
}
REFUSED_FORMATS = {
    "duration", "idn-email", "idn-hostname", "ipv6", "iri", "iri-reference", "json-pointer",
    "regex", "relative-json-pointer", "uri-reference", "uri-template",
}  # fmt: skip


class Unsupported(ValueError):
    """The schema asks for something that cannot be guaranteed here."""


def parse(pattern: str) -> parser.SubPattern:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return parser.parse(pattern)
    except (re.error, OverflowError, RecursionError) as error:
        raise Unsupported(f"pattern {pattern}") from error


def found(pattern: str, text: str) -> bool:
    parse(pattern)
    return re.search(pattern, text) is not None


def lengths(pattern: str) -> tuple[int, int | None]:
    """The fewest and the most characters of a match that is the whole string."""
    low, high = parse(pattern).getwidth()
    ways = branches(parse(pattern))
    open_ended = any(not (starts(way) and ends(way)) for way in ways)
    return low, None if open_ended or high >= parser.MAXREPEAT else high


def branches(items) -> list[list]:
    """The alternatives of a whole pattern, looking through brackets around all of it."""
    items = list(items)
    if len(items) == 1 and items[0][0] is op.SUBPATTERN and not any(items[0][1][1:3]):
        return branches(items[0][1][3])
    if len(items) == 1 and items[0][0] is op.BRANCH:
        return [b for way in items[0][1][1] for b in branches(way)]
    return [items]


def starts(items: list) -> bool:
    return bool(items) and items[0] in ((op.AT, op.AT_BEGINNING), (op.AT, op.AT_BEGINNING_STRING))


def ends(items: list) -> bool:
    return bool(items) and items[-1] in ((op.AT, op.AT_END), (op.AT, op.AT_END_STRING))


def matching(builder, at: int, pattern: str) -> int:
    """The inside of a JSON string in which the pattern is found, as `re.search` would."""

    def whole(at: int, items: list) -> int:
        first, last = starts(items), ends(items)
        if not first:
            at = builder.repeat(at, builder.character)
        at = sequence(builder, at, items[first : len(items) - last])
        return at if last else builder.repeat(at, builder.character)

    ways = branches(parse(pattern))
    return builder.either(at, [lambda at, way=way: whole(at, way) for way in ways])


def sequence(builder, at: int, items) -> int:
    for item in items:
        at = one(builder, at, *item)
    return at


def one(builder, at: int, kind, value) -> int:
    if kind is op.BRANCH:
        return builder.either(at, [lambda at, w=w: sequence(builder, at, w) for w in value[1]])
    if kind is op.SUBPATTERN and not any(value[1:3]):
        return sequence(builder, at, value[3])
    if kind in (op.MAX_REPEAT, op.MIN_REPEAT):
        low, high, inner = value
        high = None if high is parser.MAXREPEAT else high
        return builder.repeat(at, lambda at: sequence(builder, at, inner), low, high)
    if kind in (op.LITERAL, op.NOT_LITERAL, op.ANY, op.IN):
        return builder.characters(at, *characters(kind, value))
    raise Unsupported(f"{str(kind).lower()} in a pattern")


def characters(kind, value) -> tuple[frozenset[int], bool]:
    """A character class: the characters in it, and whether all others beyond ASCII are too."""
    if kind is op.ANY:
        return PRINTABLE, True
    if kind is op.LITERAL:
        return frozenset([value]), False
    if kind is op.NOT_LITERAL:
        return PRINTABLE - {value}, value < 0x80
    found, negated, ascii_only = set(), False, True
    for part, argument in value:
        if part is op.NEGATE:
            negated = True
        elif part is op.LITERAL:
            found.add(argument)
            ascii_only &= argument < 0x80
        elif part is op.RANGE:
            low, high = argument
            found |= set(range(low, min(high, low + MANY) + 1))
            ascii_only &= high < 0x80
        elif part is op.CATEGORY:
            # Python counts letters and digits of all scripts, so stay with ASCII when negating.
            found |= CATEGORIES[argument]
            ascii_only = False
        else:
            raise Unsupported(f"{str(part).lower()} in a pattern")
    return (PRINTABLE - found, ascii_only) if negated else (frozenset(found), False)


def digits_between(low: str, high: str) -> list[list[tuple[int, int]]]:
    """Numbers of one length, from `low` to `high`, as rows of digit ranges."""
    if not low:
        return [[]]
    a, b = int(low[0]), int(high[0])
    nines, zeros = "9" * (len(low) - 1), "0" * (len(low) - 1)
    if a == b:
        return [[(a, a), *rest] for rest in digits_between(low[1:], high[1:])]
    rows = []
    if low[1:] != zeros:
        rows += [[(a, a), *rest] for rest in digits_between(low[1:], nines)]
        a += 1
    if high[1:] != nines:
        rows += [[(b, b), *rest] for rest in digits_between(zeros, high[1:])]
        b -= 1
    return rows + ([[(a, b), *[(0, 9)] * len(zeros)]] if a <= b else [])


def integers_between(builder, at: int, low: int | None, high: int | None, tail: Callable) -> int:
    """Integers from `low` to `high`, where None is no limit. `tail` adds what follows each."""
    ways = []

    def positive(low: int, high: int | None, sign: str) -> None:
        size = len(str(low))
        last = max(size, len(str(high))) if high is not None else size
        for n in range(size, last + 1):
            smallest = low if n == size else 10 ** (n - 1)
            largest = high if n == last and high is not None else 10**n - 1
            for row in digits_between(str(smallest), str(largest)):
                ways.append((sign, row, False))
        if high is None:  # any longer number
            ways.append((sign, [(1, 9), *[(0, 9)] * size], True))

    if high is None or high >= 0:
        positive(max(low or 0, 0), high, "")
    if low is None or low < 0:
        positive(max(-high, 1) if high is not None else 1, None if low is None else -low, "-")

    def digit(at: int, low: int, high: int) -> int:
        return builder.read(at, sum(1 << b for b in range(48 + low, 49 + high)))

    def write(at: int, sign: str, row: list[tuple[int, int]], longer: bool) -> int:
        at = builder.text(at, sign)
        for low, high in row:
            at = digit(at, low, high)
        return builder.repeat(at, lambda at: digit(at, 0, 9)) if longer else at

    if not ways:
        raise Unsupported("a minimum is above its maximum")
    return tail(builder.either(at, [lambda at, w=w: write(at, *w) for w in ways]))
