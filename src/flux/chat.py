"""Text in and tokens out, and the other way round.

Every model was trained on a chat format of its own, and its snapshot contains the format as a
Jinja template. Using that template is what makes a server work with more than one model.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from functools import cached_property
from pathlib import Path

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from . import tools
from .constrain import token_bytes
from .web import BadRequest

ROLES = ("system", "user", "assistant", "tool")
OWN = {"messages", "tools", "add_generation_prompt"}


def refuse(message: str) -> None:
    raise TemplateError(message)


def compiled(source: str):
    """A template with what Hugging Face offers to it. The sandbox is needed because it comes with
    the model, from somebody else."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = lambda value, indent=None: json.dumps(
        value, ensure_ascii=False, indent=indent
    )
    env.globals["raise_exception"] = refuse
    env.globals["strftime_now"] = lambda form: datetime.now().strftime(form)
    return env.from_string(source)


FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
"""What `Text.load` may read from the snapshot of a model."""


class Until:
    """Passes the pieces of a text on up to the first of the texts `ends`, which is left out. What
    could be the beginning of one is held back. The rest of the pieces is not read."""

    def __init__(self, pieces: Iterable[str | list], ends: Sequence[str]) -> None:
        self.pieces, self.ends, self.reached = pieces, ends, False

    def __iter__(self) -> Iterator[str | list]:
        held = ""
        for piece in self.pieces:
            if isinstance(piece, list):  # calls, which come last
                if held:
                    yield held
                yield piece
                return
            held += piece
            found = [(at + len(end), at) for end in self.ends if (at := held.find(end)) >= 0]
            # The one that is complete first, so that it does not matter how the text is cut.
            keep = min(found)[1] if found else self._certain(held)
            if keep:
                yield held[:keep]
            if found:
                self.reached = True
                return
            held = held[keep:]
        if held:
            yield held

    def _certain(self, text: str) -> int:
        """The length of the text without what could be the beginning of an end."""
        longest = max(map(len, self.ends), default=1) - 1
        for at in range(max(0, len(text) - longest), len(text)):
            if any(end.startswith(text[at:]) for end in self.ends):
                return at
        return len(text)


class Text:
    """Turns chat messages into tokens and tokens back into text."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        stop_tokens: Iterable[int],
        template: str | None = None,
        named: dict[str, str] | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        # A model can have more tokens than its tokenizer knows, and may even choose one of them.
        self.vocab_size = vocab_size or tokenizer.get_vocab_size()
        self.stop_tokens = frozenset(stop_tokens)
        self.template = compiled(template) if template else None
        self.named = named or {}  # special tokens that the template may ask for
        # Calls are held to the format of Qwen2.5 and Qwen3. Others write them differently.
        self.can_call = bool(
            template
            and all(part in template for part in (tools.BEGIN, tools.END, '"arguments'))
            and tokenizer.token_to_id(tools.BEGIN) is not None
        )

    @classmethod
    def load(cls, path: Path) -> Text:
        """From the snapshot of a model."""

        def read(name: str) -> dict:
            file = path / name
            return json.loads(file.read_text()) if file.exists() else {}

        config = read("tokenizer_config.json")
        separate = path / "chat_template.jinja"
        template = separate.read_text() if separate.exists() else config.get("chat_template")
        if isinstance(template, list):  # several with names
            template = {t["name"]: t["template"] for t in template}.get("default")
        named = {}
        for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
            token = config.get(name)
            named[name] = (token.get("content") if isinstance(token, dict) else token) or ""
        model = read("config.json")
        ends = read("generation_config.json").get("eos_token_id")
        ends = model.get("eos_token_id") if ends is None else ends
        ends = [] if ends is None else [ends] if isinstance(ends, int) else ends
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        return cls(tokenizer, ends, template, named, model.get("vocab_size"))

    def chat_prompt(
        self, messages: object, offered: Sequence[dict] = (), options: object = None
    ) -> list[int]:
        """`options` are for the template, such as {"enable_thinking": false} for Qwen3."""
        if self.template is None:
            raise BadRequest("this model has no chat format, so use /v1/completions")
        if offered and not self.can_call:
            raise BadRequest("the format in which this model calls tools is not supported")
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a non-empty list")
        options = {} if options is None else options
        if not isinstance(options, dict) or OWN & options.keys():
            raise BadRequest(f"chat_template_kwargs must be an object without {', '.join(OWN)}")
        plain = []
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                raise BadRequest(f"each message needs a role: {', '.join(ROLES)}")
            calls = m.get("tool_calls") if m["role"] == "assistant" else None
            if not isinstance(m.get("content"), str) and not (calls and m.get("content") is None):
                raise BadRequest("only text content is supported")
            m = {name: value for name, value in m.items() if name != "tool_calls"}
            m["content"] = m.get("content") or ""
            plain.append(m | {"tool_calls": tools.earlier_calls(calls)} if calls else m)
        try:
            text = self.template.render(
                **self.named,
                **options,
                messages=plain,
                tools=list(offered) or None,
                add_generation_prompt=True,
            )
        except (TemplateError, TypeError, ValueError) as error:
            raise BadRequest(f"the model's chat format refuses this: {error}") from error
        return self.encode(text)

    def prompt(self, text: object) -> list[int]:
        """The tokens of a text to continue, with the token that begins every text if the model
        has one. As in OpenAI's API, a prompt may also be a list of tokens, or a list of prompts,
        but of only one."""
        if isinstance(text, list) and text and isinstance(text[0], list | str):
            if len(text) > 1:
                raise BadRequest("send one request for each prompt")
            text = text[0]
        if isinstance(text, list):
            return self.known(text)
        return self.encode(text, begin=True)

    def known(self, tokens: object) -> list[int]:
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(type(token) is int for token in tokens)
        ):
            raise BadRequest("this must be a list of tokens")
        if not 0 <= min(tokens) <= max(tokens) < self.vocab_size:
            raise BadRequest("the prompt has a token that does not exist")
        return tokens

    def encode(self, text: object, begin: bool = False) -> list[int]:
        if not isinstance(text, str) or not text:
            raise BadRequest("the prompt must be a non-empty string")
        return self.tokenizer.encode(text, add_special_tokens=begin).ids

    @cached_property
    def token_bytes(self) -> list[bytes]:
        """What each token stands for, which need not be a whole character."""
        table = [data or b"" for data in token_bytes(self.tokenizer, self.vocab_size)]
        for i, token in self.tokenizer.get_added_tokens_decoder().items():
            table[i] = token.content.encode()
        return table

    def pieces(self, tokens: Iterable[int]) -> Iterator[str]:
        """Printable text as soon as it is complete. A character can span several tokens."""
        decoder = DecodeStream(skip_special_tokens=True)
        for token in tokens:
            if piece := decoder.step(self.tokenizer, token):
                yield piece
