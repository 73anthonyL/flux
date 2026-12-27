"""What a JSON schema says, as far as it can be known without building an automaton."""

from __future__ import annotations

from .patterns import Unsupported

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


def opened(schema: object, root: object) -> dict:
    """The schema with its references and `allOf` written out, as far as they fit together."""
    for _ in range(10):
        if not isinstance(schema, dict):
            raise Unsupported("a part of the schema allows nothing")
        rest = {k: v for k, v in schema.items() if k in RESTRICTING}
        if "$ref" in rest:
            schema = merged([target(rest.pop("$ref"), root), rest])
        elif "allOf" in rest:
            schema = merged([*rest.pop("allOf"), rest])
        else:
            return rest
    raise Unsupported("a schema that always contains itself")


def target(name: object, root: object) -> object:
    if not isinstance(name, str) or not name.startswith("#"):
        raise Unsupported("$ref to another document")
    found = root
    for part in name.removeprefix("#").split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(found, dict) or part not in found:
            raise Unsupported(f"$ref to {name}, which does not exist")
        found = found[part]
    return {} if found is True else found


ALL_KINDS = {"string", "number", "object", "array", "boolean", "null"}


def kinds_of(schema: dict, written: bool) -> set[str]:
    """The types of the values that fit, or of those that are written. Integers are numbers."""
    if "enum" in schema or "const" in schema:
        values = schema.get("enum", [schema.get("const")])
        return {kind for v in values for kind in ALL_KINDS if has_type(v, kind)}
    kinds = schema.get("type")
    if kinds is None:
        plain = written and not {"anyOf", "oneOf"} & set(schema) and set(schema)
        kinds = implied_types(schema) if plain else ALL_KINDS
    kinds = {kinds} if isinstance(kinds, str) else set(kinds)
    return {"number" if kind == "integer" else kind for kind in kinds}


def misses(written: object, other: object, root: object, depth: int = 0) -> bool:
    """Whether nothing that is written for one schema fits the other. False means not sure."""
    if depth > 3 or not isinstance(written, dict) or not isinstance(other, dict):
        return other is False
    written, other = opened(written, root), opened(other, root)
    both = kinds_of(written, written=True) & kinds_of(other, written=False)
    if not both:
        return True
    if all({"enum", "const"} & set(schema) for schema in (written, other)):
        mine, theirs = (s.get("enum", [s.get("const")]) for s in (written, other))
        return not any(value in theirs for value in mine)
    if both != {"object"}:
        return False
    named, always = written.get("properties", {}), set(written.get("required", []))
    others_named = other.get("properties", {})
    # An object is written with the properties that the schema names and no others.
    known = (named or always) and not {"anyOf", "oneOf"} & set(written)
    if known and set(other.get("required", [])) - set(named) - always:
        return True
    closed = other.get("additionalProperties") is False and not other.get("patternProperties")
    if closed and always - set(others_named):
        return True
    return any(
        misses(named.get(key, {}), others_named[key], root, depth + 1)
        for key in always & set(others_named)
    )


def exclusive(ways: list[dict], root: object) -> list[dict]:
    """The parts of a `oneOf`, changed so that nothing written for one of them fits another.

    If another part requires a property that is optional here, it is never written here.
    """
    result = []
    for i, way in enumerate(ways):
        way = opened(way, root)
        for other in ways[:i] + ways[i + 1 :]:
            if misses(way, other, root):
                continue
            named, always = way.get("properties", {}), way.get("required", [])
            theirs = opened(other, root).get("required", [])
            extra = next((key for key in theirs if key in named and key not in always), None)
            if extra is None:
                raise Unsupported("oneOf with parts that may overlap")
            way = way | {"properties": {k: v for k, v in named.items() if k != extra}}
            if not misses(way, other, root):
                raise Unsupported("oneOf with parts that may overlap")
        result.append(way)
    return result
