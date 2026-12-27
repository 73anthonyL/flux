"""An OpenAI-compatible HTTP server, using only the standard library for HTTP.

    python -m flux.server --model /path/to/Qwen2.5-1.5B-Instruct

One thread owns the engine and runs steps for as long as there is work. Each HTTP connection has
a thread of its own, which submits a request and then waits for that request's tokens. Requests
that arrive while others are running join the next step, so concurrent clients are batched
together without knowing about each other.
"""

from __future__ import annotations

import argparse
import itertools
import json
import queue
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from . import parallel, tools
from .compiler import Compiler, compile_now
from .constrain import Guide, Rules, Vocabulary, token_bytes
from .engine import Engine
from .executor import TorchExecutor
from .grammar import Grammar
from .graphs import CudaRecorder
from .kv_cache import KVCache, MainMemory
from .model import Qwen2
from .monitor import Monitor
from .patterns import Unsupported
from .scheduler import Request, SchedulerConfig
from .web import BadRequest, HttpServer, JsonHandler

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class Stream:
    """The tokens of one request, as they are produced."""

    def __init__(self, request: Request) -> None:
        self.request = request
        self.events: queue.SimpleQueue[int | Exception | None] = queue.SimpleQueue()
        self.sent = len(request.begun)
        for token in request.begun:
            self.events.put(token)
        self.taken: list[int] = []  # by the iterator below, since somebody last looked

    def __iter__(self) -> Iterator[int]:
        while (event := self.events.get()) is not None:
            if isinstance(event, Exception):
                raise event
            self.taken.append(event)
            yield event


class Serving:
    """Runs the engine on its own thread. The other methods may be called from any thread."""

    def __init__(self, engine: Engine) -> None:
        self.engine, self.monitor = engine, Monitor(engine)
        self.failure: Exception | None = None
        self._ids = itertools.count()
        self._inbox: queue.SimpleQueue[tuple[str, Stream | None]] = queue.SimpleQueue()
        self._streams: dict[int, Stream] = {}
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()

    def submit(self, prompt: list[int], max_new_tokens: int, **options: object) -> Stream:
        arrival = self.engine.executor.now()
        request = Request(next(self._ids), prompt, max_new_tokens, arrival=arrival, **options)
        stream = Stream(request)
        if request.begun and (
            request.begun[-1] in request.stop_tokens or len(request.begun) >= max_new_tokens
        ):  # the other server only failed to say that this was the end
            stream.events.put(None)
        else:
            self._inbox.put(("submit", stream))
        return stream

    def cancel(self, stream: Stream) -> None:
        self._inbox.put(("cancel", stream))

    def close(self) -> None:
        self._inbox.put(("close", None))
        self._thread.join()

    def _loop(self) -> None:
        while True:
            # Sleep only when there is nothing to run. Otherwise take what has arrived and go on.
            while not self.engine.has_work or not self._inbox.empty():
                action, stream = self._inbox.get()
                if action == "close":
                    return
                self._handle(action, stream)
            try:
                record, finished = self.engine.step()
            except Exception as error:  # the KV cache can no longer be trusted
                self.failure = error
                for stream in self._streams.values():
                    stream.events.put(RuntimeError(f"the engine failed: {error}"))
                self._refuse_everything()
                return
            for stream in self._streams.values():
                request = stream.request
                self.monitor.tokens_arrived(request, stream.sent - len(request.begun))
                for token in request.output[stream.sent :]:
                    stream.events.put(token)
                    stream.sent += 1
            self.monitor.step_ended(record, finished)
            for request in finished:
                self._streams.pop(request.id).events.put(None)

    def _handle(self, action: str, stream: Stream) -> None:
        request = stream.request
        if action == "submit":
            try:
                self.engine.scheduler.add(request)
                self._streams[request.id] = stream
            except ValueError as error:
                stream.events.put(error)
        elif self._streams.pop(request.id, None):  # it may have finished in the meantime
            self.engine.scheduler.cancel(request)
            self.monitor.cancelled()

    def _refuse_everything(self) -> None:
        while True:
            action, stream = self._inbox.get()
            if action == "close":
                return
            if action == "submit":
                stream.events.put(RuntimeError("the engine has stopped"))


ROLES = ("system", "user", "assistant", "tool")


class Text:
    """Turns chat messages into tokens and tokens back into text."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        ends = map(tokenizer.token_to_id, ("<|im_end|>", "<|endoftext|>"))
        self.stop_tokens = frozenset(t for t in ends if t is not None)

    def chat_prompt(self, messages: object, offered: Sequence[dict] = ()) -> list[int]:
        """The ChatML format Qwen2.5 was trained on."""
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a non-empty list")
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                raise BadRequest(f"each message needs a role: {', '.join(ROLES)}")
            only_calls = (
                m.get("content") is None and m["role"] == "assistant" and m.get("tool_calls")
            )
            if not only_calls and not isinstance(m.get("content"), str):
                raise BadRequest("only text content is supported")
        if messages[0]["role"] != "system":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}, *messages]
        text = ""
        for i, m in enumerate(messages):
            role, content = m["role"], m.get("content") or ""
            if i == 0 and offered:
                content += tools.instructions(offered)
            if role == "tool":  # results that follow each other share one turn
                text += "" if messages[i - 1]["role"] == "tool" else "<|im_start|>user"
                text += f"\n<tool_response>\n{content}\n</tool_response>"
                last = i + 1 == len(messages) or messages[i + 1]["role"] != "tool"
                text += "<|im_end|>\n" if last else ""
            elif role == "assistant" and m.get("tool_calls"):
                text += "<|im_start|>assistant" + (f"\n{content}" if content else "")
                text += tools.earlier_calls(m["tool_calls"]) + "<|im_end|>\n"
            else:
                text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        return self.encode(text + "<|im_start|>assistant\n")

    def encode(self, text: object) -> list[int]:
        """The tokens of a text. As in OpenAI's API, a prompt may also be a list of tokens."""
        if isinstance(text, list) and text and all(type(token) is int for token in text):
            if not 0 <= min(text) <= max(text) < self.tokenizer.get_vocab_size():
                raise BadRequest("the prompt has a token that does not exist")
            return text
        if not isinstance(text, str) or not text:
            raise BadRequest("the prompt must be a non-empty string")
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def pieces(self, tokens: Iterable[int]) -> Iterator[str]:
        """Printable text as soon as it is complete. A character can span several tokens."""
        decoder = DecodeStream(skip_special_tokens=True)
        for token in tokens:
            if piece := decoder.step(self.tokenizer, token):
                yield piece


class Formats:
    """Compiles the schemas that clients ask for and keeps the latest ones."""

    KEEP = 8  # with at most 70 MB of GPU memory each for Qwen2.5

    def __init__(
        self,
        text: Text,
        vocab_size: int,
        device: torch.device,
        compile_: Callable[[str, object], Grammar] = compile_now,
    ) -> None:
        tokens = token_bytes(text.tokenizer, vocab_size)
        self.vocabulary = Vocabulary(tokens, text.stop_tokens, text.encode, device)
        self.tokenizer, self.compile = text.tokenizer, compile_
        self.rules: dict[str, Future[Rules]] = {}
        self.lock = threading.Lock()

    def get(self, kind: str, wanted: object) -> Rules:
        """The rules for a schema or a list of tools. Requests for the same ones share them, and
        only wait if they are still being compiled. A refusal is remembered as well."""
        key = json.dumps([kind, wanted])
        with self.lock:
            found = self.rules.pop(key, None)
            new = found is None
            if new:
                found = Future()
                if len(self.rules) >= self.KEEP:
                    del self.rules[next(iter(self.rules))]
            self.rules[key] = found  # the latest one is last
        if new:
            try:
                found.set_result(Rules(self.compile(kind, wanted), self.vocabulary))
            except Exception as error:
                found.set_exception(error)
        try:
            return found.result()
        except Unsupported as error:
            raise BadRequest(f"this schema is not supported: {error}") from error
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as error:
            raise BadRequest("the schema is not valid") from error
        except RuntimeError as error:  # maybe not the fault of this schema, so it may try again
            with self.lock:
                if self.rules.get(key) is found:
                    del self.rules[key]
            raise BadRequest("the schema could not be compiled") from error

    def guide(self, wanted: object, prompt_tokens: int) -> Guide | None:
        """`response_format` of OpenAI's API."""
        kind = wanted.get("type") if isinstance(wanted, dict) else wanted
        if kind in (None, "text"):
            return None
        if kind == "json_object":
            schema: object = {"type": "object"}
        elif kind == "json_schema" and isinstance(wanted.get("json_schema"), dict):
            schema = wanted["json_schema"].get("schema", {})
        else:
            raise BadRequest("response_format must be text, json_object or json_schema")
        return Guide(self.get("schema", schema), prompt_tokens)

    def calls(self, offered: list[dict], required: bool, prompt_tokens: int) -> Guide:
        """Holds calls to the schemas of the tools, from the token that announces one."""
        rules = self.get("tools", offered)
        trigger = None if required else self.tokenizer.token_to_id(tools.BEGIN)
        return Guide(rules, prompt_tokens, trigger)


UNSUPPORTED = {"n": 1, "stop": None, "logprobs": None}


def make_handler(
    serving: Serving, text: Text, formats: Formats, model_name: str
) -> type[JsonHandler]:
    class Handler(JsonHandler):
        streaming = False

        def do_GET(self) -> None:
            if self.path == "/health":
                ok = serving.failure is None
                self.reply(200 if ok else 500, {"status": "ok" if ok else str(serving.failure)})
            elif self.path == "/metrics":
                self.reply_text(200, serving.monitor.text(), "text/plain; version=0.0.4")
            elif self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self.fail(404, "not found")

        def do_POST(self) -> None:
            chat = self.path == "/v1/chat/completions"
            if not chat and self.path != "/v1/completions":
                return self.fail(404, "not found")
            try:
                body = self.read_body()
                usable, required = self.wanted_tools(body) if chat else ([], False)
                prompt = (
                    text.chat_prompt(body.get("messages"), usable)
                    if chat
                    else text.encode(body.get("prompt"))
                )
                limit = body.get("max_completion_tokens") or body.get("max_tokens") or 256
                if not isinstance(limit, int) or limit < 1:
                    raise BadRequest("max_tokens must be a positive integer")
                options = self.sampling(body)
                if body.get("answer_so_far"):
                    options["begun"] = tuple(text.encode(body["answer_so_far"]))
                options["guide"] = formats.guide(body.get("response_format"), len(prompt))
                if body.get("ignore_eos") and (usable or options["guide"]):
                    raise BadRequest("ignore_eos cannot be used with tools or response_format")
                if usable and options["guide"]:
                    raise BadRequest("tools and response_format cannot be used together")
                if usable:
                    options["guide"] = formats.calls(usable, required, len(prompt))
            except (BadRequest, tools.BadTools) as error:
                return self.fail(400, str(error))

            # Like vLLM's option of this name, for measurements with answers of a known length.
            stop_tokens = frozenset() if body.get("ignore_eos") else text.stop_tokens
            stream = serving.submit(prompt, limit, stop_tokens=stop_tokens, **options)
            pieces = text.pieces(stream)
            try:
                # Wait for the first piece before answering, so that errors get a proper status.
                first = next(pieces, "")
                pieces = itertools.chain([first], pieces)
                pieces = tools.separate(pieces) if usable else pieces
                if body.get("stream"):
                    self.send_events(chat, stream, pieces, "answer_so_far" in body)
                else:
                    self.send_whole(chat, stream, pieces)
            except ConnectionError:
                pass  # the client has left
            except ValueError as error:
                self.fail(400, str(error))
            except RuntimeError as error:
                if not self.streaming:  # otherwise the missing [DONE] tells the client
                    self.fail(500, str(error))
            finally:
                serving.cancel(stream)  # does nothing if it has finished

        def wanted_tools(self, body: dict) -> tuple[list[dict], bool]:
            """The tools that may be called, and whether one has to be."""
            if not body.get("tools"):
                return [], False
            return tools.choose(tools.check(body["tools"]), body.get("tool_choice"))

        def read_body(self) -> dict:
            body = self.parse(self.read_raw())
            for name, allowed in UNSUPPORTED.items():
                if body.get(name) not in (None, False, allowed):
                    raise BadRequest(f"{name} is not supported")
            return body

        def sampling(self, body: dict) -> dict:
            """Greedy unless a temperature is given, unlike OpenAI, whose default is 1."""

            def number(name: str, default: float, low: float, high: float) -> float:
                value = default if body.get(name) is None else body[name]
                if not isinstance(value, int | float) or not low <= value <= high:
                    raise BadRequest(f"{name} must be between {low} and {high}")
                return value

            seed = body.get("seed")
            return {
                "temperature": number("temperature", 0.0, 0, 2),
                "top_p": number("top_p", 1.0, 0, 1),
                "seed": secrets.randbits(32) if seed is None else seed,
            }

        def envelope(self, chat: bool, stream: Stream, choice: dict, chunk: bool) -> dict:
            kind = "chat.completion" if chat else "text_completion"
            return {
                "id": f"flux-{stream.request.id}",
                "object": kind + (".chunk" if chat and chunk else ""),
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "finish_reason": None} | choice],
            }

        def why_finished(self, stream: Stream, called: bool) -> dict:
            request = stream.request
            stopped = request.tokens[-1] in request.stop_tokens
            reason = "tool_calls" if called else "stop"
            return {"finish_reason": reason if stopped else "length"}

        def send_whole(self, chat: bool, stream: Stream, pieces: Iterator[str | list]) -> None:
            parts = list(pieces)
            calls = parts.pop() if parts and isinstance(parts[-1], list) else []
            text = "".join(parts)
            message: dict = {"role": "assistant", "content": text}
            if calls:
                message |= {"content": text.rstrip() or None, "tool_calls": calls}
            choice = {"message": message} if chat else {"text": text}
            choice |= self.why_finished(stream, bool(calls))
            request = stream.request
            made = len(request.output)
            usage = {
                "prompt_tokens": len(request.prompt),
                "completion_tokens": made,
                "total_tokens": len(request.prompt) + made,
                "prompt_tokens_details": {"cached_tokens": request.cached_tokens},
            }
            self.reply(200, self.envelope(chat, stream, choice, chunk=False) | {"usage": usage})

        def send_events(
            self, chat: bool, stream: Stream, pieces: Iterator[str | list], report: bool
        ) -> None:
            """A router asks for a `report`: the tokens behind each event, in a comment before it.
            Should this server fail, another one can then go on from there."""
            self.streaming = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send(choice: dict) -> None:
                event = f"data: {json.dumps(self.envelope(chat, stream, choice, chunk=True))}\n\n"
                if report:
                    event = f": {json.dumps(stream.taken)}\n{event}"
                    stream.taken.clear()
                self.wfile.write(event.encode())

            if chat:
                send({"delta": {"role": "assistant", "content": ""}})
            called = False
            for piece in pieces:
                if isinstance(piece, str):
                    send({"delta": {"content": piece}} if chat else {"text": piece})
                    continue
                for i, call in enumerate(piece):
                    send({"delta": {"tool_calls": [{"index": i} | call]}})
                    called = True
            finish = self.why_finished(stream, called)
            send(({"delta": {}} if chat else {"text": ""}) | finish)
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="a Qwen2.5 snapshot directory")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; found if left out")
    parser.add_argument("--gpus", type=int, default=1, help="split the model over this many")
    parser.add_argument("--kv-gb", type=float, default=2.0, help="on each GPU")
    parser.add_argument(
        "--main-memory-gb",
        type=float,
        default=0.0,
        help="keep cached prompts here once --kv-gb is full; for GPUs with memory of their own",
    )
    parser.add_argument("--max-running", type=int, default=64)
    parser.add_argument(
        "--graphs", action="store_true", help="record decode steps as CUDA graphs when starting"
    )
    parser.add_argument(
        "--batch-invariant",
        action="store_true",
        help="give the same answer to the same seed whoever else is served; slower",
    )
    parser.add_argument(
        "--first-token-target",
        type=float,
        help="serve requests first that can still get their first token within this many seconds",
    )
    parser.add_argument(
        "--draft-tokens", type=int, default=0, help="guess this many tokens ahead; 0 is off"
    )
    parser.add_argument(
        "--overlap", action="store_true", help="launch a step while the one before still runs"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if (args.gpus > 1) + args.graphs + args.batch_invariant > 1:
        parser.error("--gpus, --graphs and --batch-invariant cannot be combined")

    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    dtype = torch.float32 if device == "cpu" else torch.float16
    if args.gpus > 1:
        model, others = parallel.load(args.model, device, dtype, args.gpus)
    else:
        model, others = Qwen2.load(args.model, device, dtype), None
    if args.batch_invariant:
        model.make_invariant()
    block = 16
    blocks, slots = (
        TorchExecutor.blocks_that_fit(model.config, block, int(size * 1e9), dtype.itemsize)
        for size in (args.kv_gb, args.main_memory_gb)
    )
    recorder = CudaRecorder() if args.graphs else None
    executor = TorchExecutor(model, blocks, block, record=recorder, num_slots=slots, others=others)
    executor.record_all(args.max_running)
    engine = Engine(
        executor,
        KVCache(blocks, block, main_memory=MainMemory(slots) if slots else None),
        SchedulerConfig(
            max_running=args.max_running,
            draft_tokens=args.draft_tokens,
            overlap=args.overlap,
            first_token_target=args.first_token_target,
        ),
    )
    text = Text(Tokenizer.from_file(str(args.model / "tokenizer.json")))
    formats = Formats(text, model.config.vocab_size, model.device, Compiler())
    handler = make_handler(Serving(engine), text, formats, args.model.name)
    server = HttpServer((args.host, args.port), handler)
    attention = type(engine.executor.decode_attention).__name__
    print(f"http://{args.host}:{args.port}/v1 on {device}, {attention}, {blocks * block} KV tokens")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
