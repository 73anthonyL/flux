"""Tool calls: OpenAI's API on the outside, the format Qwen2.5 was trained on inside.

The model announces a call with the token <tool_call> and then writes the name of a function and its
arguments as JSON. From that token on, the output is held to the schemas of the functions.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Iterator

from .constrain import MARKS
from .grammar import Grammar
from .patterns import Unsupported

BEGIN, END = "<tool_call>", "</tool_call>"
INSTRUCTIONS = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>{}\n"
    "</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{{"name": <function-name>, "arguments": <args-json-object>}}\n</tool_call>'
)


class BadTools(ValueError):
    """The client's list of tools, or a message about them, makes no sense."""


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def instructions(tools: list[dict]) -> str:
    """What the system prompt says about the tools."""
    return INSTRUCTIONS.format("".join("\n" + json_text(tool) for tool in tools))


def earlier_calls(calls: object) -> str:
    """The calls of an earlier assistant message, as the model wrote them."""
    text = ""
    try:
        for call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            text += f'\n{BEGIN}\n{{"name": "{name}", "arguments": {json_text(arguments)}}}\n{END}'
    except (KeyError, TypeError, ValueError) as error:
        raise BadTools("tool_calls need a function with a name and arguments in JSON") from error
    return text


def check(tools: object) -> list[dict]:
    if not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools):
        raise BadTools("tools must be a list")
    names = set()
    for tool in tools:
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise BadTools("each tool must have the type function, and a function")
        name = function.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII):
            raise BadTools("a function needs a name of letters, digits, dots, _ and -")
        if name in names:
            raise BadTools(f"two functions are called {name}")
        names.add(name)
    return tools


def choose(tools: list[dict], choice: object) -> tuple[list[dict], bool]:
    """The tools that may be called according to `tool_choice`, and whether one has to be."""
    if choice in (None, "auto"):
        return tools, False
    if choice == "none":
        return [], False
    if choice == "required":
        return tools, True
    try:
        name = choice["function"]["name"]
    except (KeyError, TypeError) as error:
        raise BadTools("tool_choice must be auto, none, required or a function") from error
    named = [tool for tool in tools if tool["function"]["name"] == name]
    if not named:
        raise BadTools(f"tool_choice names {name}, which is not among the tools")
    return named, True


def calls_grammar(tools: list[dict]) -> Grammar:
    """One or more calls. Arguments match the schema of their function.

    If a schema is not supported, the arguments are only guaranteed to be a JSON object, unless the
    function asks for more with `strict`.
    """
    ways, definitions = [], {}
    for i, tool in enumerate(tools):
        function = tool["function"]
        parameters = function.get("parameters") or {"type": "object", "properties": {}}
        if parameters == {"type": "object", "properties": {}}:
            parameters = {"const": {}}
        else:
            try:
                Grammar(parameters)
            except Unsupported:
                if function.get("strict"):
                    raise
                parameters = {"type": "object"}
        definitions[str(i)] = moved(parameters, f"#/$defs/{i}")
        ways.append(
            {
                "type": "object",
                "properties": {
                    "name": {"const": function["name"]},
                    "arguments": {"$ref": f"#/$defs/{i}"},
                },
                "required": ["name", "arguments"],
            }
        )
    around = MARKS[BEGIN] + b"\n", b"\n" + MARKS[END]
    return Grammar({"anyOf": ways, "$defs": definitions}, around)


def moved(schema: object, place: str) -> object:
    """The schema with its references changed for its new place in a larger one."""
    if isinstance(schema, list):
        return [moved(part, place) for part in schema]
    if not isinstance(schema, dict):
        return schema
    result = {key: moved(value, place) for key, value in schema.items()}
    name = schema.get("$ref")
    if isinstance(name, str) and name.startswith("#"):
        result["$ref"] = place + name[1:]
    return result


def read_calls(text: str) -> list[dict]:
    """The complete calls in the text, in the words of OpenAI's API."""
    calls, at = [], text.find(BEGIN)
    while at >= 0:
        try:
            call, end = json.JSONDecoder().raw_decode(text, at + len(BEGIN + "\n"))
        except ValueError:
            break  # the output ended in the middle of it
        function = {"name": call["name"], "arguments": json_text(call["arguments"])}
        id_ = f"call_{secrets.token_hex(12)}"
        calls.append({"id": id_, "type": "function", "function": function})
        at = text.find(BEGIN, end)
    return calls


def separate(pieces: Iterator[str]) -> Iterator[str | list[dict]]:
    """The text before the first call piece by piece, and then all calls at once.

    BEGIN is a single token, so it always arrives in one piece. A model that spells it with other
    tokens has only written text, which no rules were applied to.
    """
    for piece in pieces:
        before, begin, rest = piece.partition(BEGIN)
        if before:
            yield before
        if begin:
            yield read_calls(begin + rest + "".join(pieces))
