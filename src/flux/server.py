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
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import Future

import torch

from . import parallel, tools
from .adapters import Adapter, Bank
from .chat import Text, Until
from .compiler import Compiler, compile_now
from .config import find_model
from .constrain import Guide, Rules, Vocabulary, token_bytes
from .engine import Engine
from .executor import TorchExecutor
from .grammar import Grammar
from .graphs import CudaRecorder
from .kv_cache import KVCache, MainMemory
from .model import Model
from .monitor import Monitor
from .patterns import Unsupported
from .scheduler import Request, SchedulerConfig
from .web import BadRequest, HttpServer, JsonHandler


class Stream:
    """The tokens of one request, as they are produced."""

    def __init__(self, request: Request) -> None:
        self.request = request
        self.events: queue.SimpleQueue[int | Exception | None] = queue.SimpleQueue()
        self.sent = len(request.begun)
        self.taken: list[int] = []  # by the iterator below, since somebody last looked
        self.read = 0  # tokens that the iterator has given out

    def replay(self) -> None:
        for token in self.request.begun:
            self.events.put(token)

    def __iter__(self) -> Iterator[int]:
        while (event := self.events.get()) is not None:
            if isinstance(event, Exception):
                raise event
            self.taken.append(event)
            self.read += 1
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
            stream.replay()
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
                stream.replay()  # not earlier, because a refusal must be the first event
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

    def choice(self, wanted: object, prompt_tokens: int) -> Guide | None:
        """`structured_outputs` of vLLM's API, of which only `choice` is supported."""
        if wanted is None:
            return None
        texts = wanted.get("choice") if isinstance(wanted, dict) and len(wanted) == 1 else None
        if (
            not isinstance(texts, list)
            or not texts
            or not all(isinstance(text, str) and text for text in texts)
        ):
            raise BadRequest('structured_outputs must be {"choice": [one or more texts]}')
        return Guide(self.get("choice", texts), prompt_tokens)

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


UNSUPPORTED = {"n": 1}


def make_handler(
    serving: Serving,
    text: Text,
    formats: Formats,
    model_name: str,
    adapters: Collection[str] = (),
) -> type[JsonHandler]:
    class Handler(JsonHandler):
        streaming = False

        def do_GET(self) -> None:
            if self.path == "/health":
                if serving.failure is not None:
                    self.reply(500, {"status": str(serving.failure)})
                elif self.server.leaving:
                    self.reply(503, {"status": "leaving"})
                else:
                    self.reply(200, {"status": "ok"})
            elif self.path == "/metrics":
                self.reply_text(200, serving.monitor.text(), "text/plain; version=0.0.4")
            elif self.path == "/state":
                self.reply(200, serving.monitor.state())
            elif self.path == "/v1/models":
                models = [{"id": model_name, "object": "model"}]
                models += [
                    {"id": name, "object": "model", "parent": model_name} for name in adapters
                ]
                self.reply(200, {"object": "list", "data": models})
            else:
                self.fail(404, "not found")

        def do_POST(self) -> None:
            chat = self.path == "/v1/chat/completions"
            try:
                body = self.read_body()
                if not chat and self.path != "/v1/completions":
                    return self.fail(404, "not found")
                if self.server.refusing:
                    return self.fail(503, "this server is leaving")
                usable, required = self.wanted_tools(body) if chat else ([], False)
                prompt = (
                    text.chat_prompt(body.get("messages"), usable, body.get("chat_template_kwargs"))
                    if chat
                    else text.prompt(body.get("prompt"))
                )
                given = [body.get(name) for name in ("max_completion_tokens", "max_tokens")]
                limit = next((n for n in given if n is not None), 256)
                if type(limit) is not int or limit < 1:
                    raise BadRequest("max_tokens must be a positive integer")
                options = self.sampling(body) | {"adapter": self.wanted_adapter(body)}
                options["alternatives"] = self.wanted_logprobs(body, chat)
                if usable and options["alternatives"] is not None:
                    raise BadRequest("logprobs cannot be used with tools")
                options["echo"] = bool(body.get("echo"))
                options["guess_ahead"] = body.get("guess_ahead", True) is not False
                if options["echo"] and (chat or body.get("stream")):
                    raise BadRequest("echo is only for texts in one piece")
                ends = self.wanted_ends(body)
                more = body.get("stream_options") or {}
                if not isinstance(more, dict):
                    raise BadRequest("stream_options must be an object")
                if body.get("answer_so_far"):
                    options["begun"] = tuple(text.known(body["answer_so_far"]))
                choice = formats.choice(body.get("structured_outputs"), len(prompt))
                options["guide"] = formats.guide(body.get("response_format"), len(prompt))
                if (choice is not None) + (options["guide"] is not None) + bool(usable) > 1:
                    raise BadRequest(
                        "tools, response_format and structured_outputs cannot be used together"
                    )
                options["guide"] = options["guide"] or choice
                if body.get("ignore_eos") and (usable or options["guide"]):
                    raise BadRequest("ignore_eos cannot be used with rules for the output")
                if usable:
                    options["guide"] = formats.calls(usable, required, len(prompt))
            except (BadRequest, tools.BadTools) as error:
                return self.fail(400, str(error))
            except ConnectionError:
                raise
            except Exception as error:
                # Without an answer, a router would take this worker for dead, and the next one too.
                return self.fail(400, f"this request is not valid: {error}")

            # Like vLLM's option of this name, for measurements with answers of a known length.
            stop_tokens = frozenset() if body.get("ignore_eos") else text.stop_tokens
            stream = serving.submit(prompt, limit, stop_tokens=stop_tokens, **options)
            pieces = text.pieces(stream)
            try:
                # Wait for the first piece before answering, so that errors get a proper status.
                first = next(pieces, "")
                pieces = itertools.chain([first], pieces)
                pieces = Until(tools.separate(pieces) if usable else pieces, ends)
                if body.get("stream"):
                    usage = bool(more.get("include_usage"))
                    self.send_events(chat, stream, pieces, "answer_so_far" in body, usage)
                else:
                    self.send_whole(chat, stream, pieces)
            except ConnectionError:
                pass  # the client has left
            except Exception as error:
                if not self.streaming:  # otherwise the missing [DONE] tells the client
                    self.fail(400 if isinstance(error, ValueError) else 500, str(error))
            finally:
                serving.cancel(stream)  # does nothing if it has finished

        def wanted_adapter(self, body: dict) -> str | None:
            """Without adapters any name means the model, because there is only one."""
            name = body.get("model")
            if not adapters or name in (None, model_name):
                return None
            if name not in adapters:
                raise BadRequest(f"there is no model called {name}")
            return name

        def wanted_logprobs(self, body: dict, chat: bool) -> int | None:
            """How many alternatives to report. Chats say with `logprobs` whether they want any and
            with `top_logprobs` how many, and the older kind says how many with `logprobs`."""
            wanted, name = body.get("logprobs"), "top_logprobs" if chat else "logprobs"
            if wanted is None or wanted is False:
                return None
            if chat and wanted is not True:
                raise BadRequest("logprobs must be true or false")
            count = body.get(name) or 0
            if type(count) is not int or not 0 <= count <= 20:
                raise BadRequest(f"{name} must be a number from 0 to 20")
            return count

        def wanted_ends(self, body: dict) -> list[str]:
            ends = body.get("stop") or []
            ends = [ends] if isinstance(ends, str) else ends
            if (
                not isinstance(ends, list)
                or len(ends) > 16
                or not all(isinstance(end, str) and end for end in ends)
            ):
                raise BadRequest("stop must be a text or a list of at most 16")
            return ends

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
                "model": stream.request.adapter or model_name,
                "choices": [{"index": 0, "finish_reason": None} | choice],
            }

        def logprobs(self, chat: bool, stream: Stream, first: int, end: int) -> dict:
            """What the model thought of the tokens from `first` to `end` of the output. Those of
            the prompt come before 0."""
            request = stream.request
            if request.alternatives is None:
                return {}

            def describe(token: int, logprob: float | None) -> dict:
                data = text.token_bytes[token]
                try:
                    name = data.decode()
                except UnicodeDecodeError:  # part of a character, for which OpenAI writes this
                    name = "bytes:" + "".join(f"\\x{b:02x}" for b in data)
                return {"token": name, "logprob": logprob, "bytes": [*data]}

            entries = []
            for i in range(first, end):
                at = len(request.prompt) + i
                likely = request.likely.get(at)  # not the first one, nor what another server chose
                entry = describe(request.tokens[at], likely and likely.logprob)
                entry["top_logprobs"] = [describe(*pair) for pair in likely.top] if likely else []
                entries.append(entry)
            if chat:
                return {"logprobs": {"content": entries}}
            older = {
                "tokens": [e["token"] for e in entries],
                "token_logprobs": [e["logprob"] for e in entries],
                "top_logprobs": [
                    {t["token"]: t["logprob"] for t in e["top_logprobs"]} for e in entries
                ],
            }
            return {"logprobs": older}

        def usage(self, stream: Stream) -> dict:
            request = stream.request
            return {
                "prompt_tokens": len(request.prompt),
                "completion_tokens": stream.read,
                "total_tokens": len(request.prompt) + stream.read,
                "prompt_tokens_details": {"cached_tokens": request.cached_tokens},
            }

        def why_finished(self, stream: Stream, pieces: Until, called: bool) -> dict:
            request = stream.request
            stopped = pieces.reached or request.tokens[-1] in request.stop_tokens
            reason = "tool_calls" if called else "stop"
            return {"finish_reason": reason if stopped else "length"}

        def send_whole(self, chat: bool, stream: Stream, pieces: Until) -> None:
            parts = list(pieces)
            calls = parts.pop() if parts and isinstance(parts[-1], list) else []
            said = "".join(parts)
            message: dict = {"role": "assistant", "content": said}
            if calls:
                message |= {"content": said.rstrip() or None, "tool_calls": calls}
            request = stream.request
            if request.echo:
                said = text.tokenizer.decode(request.prompt, skip_special_tokens=False) + said
            choice = {"message": message} if chat else {"text": said}
            choice |= self.why_finished(stream, pieces, bool(calls))
            first = -len(request.prompt) if request.echo else 0
            choice |= self.logprobs(chat, stream, first, stream.read)
            usage = {"usage": self.usage(stream)}
            self.reply(200, self.envelope(chat, stream, choice, chunk=False) | usage)

        def send_events(
            self, chat: bool, stream: Stream, pieces: Until, report: bool, with_usage: bool
        ) -> None:
            """A router asks for a `report`: the tokens behind each event, in a comment before it.
            Should this server fail, another one can then go on from there."""
            self.streaming = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def write(tokens: list[int], choice: dict, **more: object) -> None:
                envelope = self.envelope(chat, stream, choice, chunk=True) | more
                start = f": {json.dumps(tokens)}\n" if report else ""
                self.wfile.write(f"{start}data: {json.dumps(envelope)}\n\n".encode())

            def send(choice: dict, **more: object) -> None:
                tokens, end = [*stream.taken], stream.read
                stream.taken.clear()
                choice |= self.logprobs(chat, stream, end - len(tokens), end)
                write(tokens, choice, **more)

            if chat:  # the first token has been read, but belongs to the next event
                write([], {"delta": {"role": "assistant", "content": ""}})
            called = False
            for piece in pieces:
                if isinstance(piece, str):
                    send({"delta": {"content": piece}} if chat else {"text": piece})
                    continue
                for i, call in enumerate(piece):
                    send({"delta": {"tool_calls": [{"index": i} | call]}})
                    called = True
            finish = self.why_finished(stream, pieces, called)
            send(({"delta": {}} if chat else {"text": ""}) | finish)
            if with_usage:
                write([], {}, choices=[], usage=self.usage(stream))
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model",
        required=True,
        help="a directory, or a name on Hugging Face, such as Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; found if left out")
    parser.add_argument(
        "--dtype",
        choices=["float16", "float32", "float64"],
        help="float16 if left out, and float32 on a CPU; more bits hardly ever round differently "
        "in another batch",
    )
    parser.add_argument("--gpus", type=int, default=1, help="split the model over this many")
    parser.add_argument("--kv-gb", type=float, default=2.0, help="on each GPU")
    parser.add_argument(
        "--main-memory-gb",
        type=float,
        default=0.0,
        help="for each GPU, keep cached prompts here once --kv-gb is full; "
        "for GPUs with memory of their own",
    )
    parser.add_argument("--max-running", type=int, default=SchedulerConfig.max_running)
    parser.add_argument(
        "--adapters",
        nargs="+",
        default=[],
        metavar="NAME=DIR",
        help="LoRA adapters from PEFT; clients choose one with the name as `model`",
    )
    parser.add_argument(
        "--adapters-at-once", type=int, default=8, help="as many are on the GPU; others wait"
    )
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
    if args.adapters and (args.gpus > 1 or args.graphs or args.batch_invariant):
        parser.error("--adapters cannot be combined with --gpus, --graphs or --batch-invariant")

    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    dtype = getattr(torch, args.dtype or ("float32" if device == "cpu" else "float16"))
    try:
        path, name = find_model(args.model)
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.gpus > 1:
        model, others = parallel.load(path, device, dtype, args.gpus)
    else:
        model, others = Model.load(path, device, dtype), None
    if args.batch_invariant:
        model.make_invariant()
    block = 16
    blocks, slots = (
        TorchExecutor.blocks_that_fit(model.config, block, int(size * 1e9), dtype.itemsize)
        for size in (args.kv_gb, args.main_memory_gb)
    )
    recorder = CudaRecorder() if args.graphs else None
    adapters = {}
    for given in args.adapters:
        called, _, folder = given.partition("=")
        adapters[called] = Adapter.load(folder, model.config, dtype)
    executor = TorchExecutor(
        model,
        blocks,
        block,
        record=recorder,
        num_slots=slots,
        others=others,
        bank=Bank(model.config, adapters, args.adapters_at_once, model.embed) if adapters else None,
    )
    executor.record_all(args.max_running)
    engine = Engine(
        executor,
        KVCache(blocks, block, main_memory=MainMemory(slots) if slots else None),
        SchedulerConfig(
            max_running=args.max_running,
            draft_tokens=args.draft_tokens,
            overlap=args.overlap,
            first_token_target=args.first_token_target,
            max_adapters=args.adapters_at_once if adapters else 0,
        ),
    )
    text = Text.load(path)
    formats = Formats(text, model.config.vocab_size, model.device, Compiler())
    handler = make_handler(Serving(engine), text, formats, name, adapters)
    server = HttpServer((args.host, args.port), handler)
    attention = type(engine.executor.decode_attention).__name__
    print(f"http://{args.host}:{args.port}/v1 on {device}, {attention}, {blocks * block} KV tokens")
    server.serve_until_told()


if __name__ == "__main__":
    main()
