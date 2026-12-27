"""The HTTP server, over real sockets, with a tiny random model and a byte-level tokenizer."""

import http.client
import io
import itertools
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import jinja2
import pytest
import torch
from test_model import TINY, hf_model

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Model
from flux.scheduler import Request, SchedulerConfig

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")
from flux import tools, web  # noqa: E402
from flux.chat import Text, Until  # noqa: E402
from flux.compiler import Compiler, compile_now  # noqa: E402
from flux.constrain import MARKS, token_bytes  # noqa: E402
from flux.grammar import Grammar  # noqa: E402
from flux.monitor import Histogram, write  # noqa: E402
from flux.patterns import Unsupported  # noqa: E402
from flux.server import Formats, HttpServer, Serving, make_handler  # noqa: E402
from flux.web import BadRequest, JsonHandler  # noqa: E402

BLOCKS = 400


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city <now>",
        "parameters": {
            "type": "object",
            "properties": {"city": {"$ref": "#/$defs/city"}, "days": {"enum": [1, 2, 3]}},
            "required": ["city", "days"],
            "$defs": {"city": {"type": "string", "maxLength": 6}},
        },
    },
}
VOCAB = 261  # bytes, three special tokens and two for tool calls
TIME = {"type": "function", "function": {"name": "time.now"}}


def byte_tokenizer():
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tokenizer.add_tokens(["<tool_call>", "</tool_call>"])
    return tokenizer


TEMPLATE = """{{ bos_token }}{% if tools %}
<|im_start|>system
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}Answer with <tool_call>{"name": .., "arguments": ..}</tool_call><|im_end|>
{% endif %}
{% for message in messages %}
    {% if message.role == "system" and not loop.first %}
        {{- raise_exception("the system message must be first") }}
    {% endif %}
    {{- "<|im_start|>" + message.role + "\n" + message.content }}
    {%- for call in message.tool_calls or [] %}
        {{- "<tool_call>" + call.function | tojson + "</tool_call>" }}
    {%- endfor %}
    {{- "<|im_end|>\n" }}
{% endfor %}
{{- "<|im_start|>assistant\n" if add_generation_prompt }}
{%- if quick is defined %}{{ quick | tojson(indent=1) }}{% endif %}"""


def byte_text() -> Text:
    tokenizer = byte_tokenizer()
    ends = map(tokenizer.token_to_id, ("<|im_end|>", "<|endoftext|>"))
    return Text(tokenizer, ends, TEMPLATE, {"bos_token": ""})


def make_engine(overlap: bool = False) -> Engine:
    config = replace(TINY, vocab_size=VOCAB)
    model = Model(config, dict(hf_model(config).state_dict()))
    settings = SchedulerConfig(max_running=16, max_step_tokens=64, overlap=overlap)
    return Engine(TorchExecutor(model, BLOCKS, 4), KVCache(BLOCKS, 4), settings)


@pytest.fixture(params=[False, True], ids=["in turn", "overlapped"])
def server(request):
    text = byte_text()
    serving = Serving(make_engine(request.param))
    formats = Formats(text, VOCAB, torch.device("cpu"))
    handler = make_handler(serving, text, formats, "tiny")
    http_server = HttpServer(("127.0.0.1", 0), handler)
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    http_server.serving, http_server.text = serving, text
    yield http_server
    http_server.shutdown()
    http_server.server_close()
    serving.close()


def post(server, body, path="/v1/completions") -> tuple[int, str]:
    connection = http.client.HTTPConnection(*server.server_address, timeout=30)
    connection.request("POST", path, body if isinstance(body, str) else json.dumps(body))
    response = connection.getresponse()
    return response.status, response.read().decode()


def events_of(body: str) -> list[dict]:
    events = [line.removeprefix("data: ") for line in body.split("\n\n") if line]
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def streamed(body: str) -> list[dict]:
    return [event["choices"][0] for event in events_of(body)]


def wait_until_idle(serving: Serving) -> None:
    deadline = time.time() + 10
    while serving.engine.has_work:
        assert time.time() < deadline, "the engine never became idle"
        time.sleep(0.01)


def test_concurrent_streams_match_requests_served_alone(server):
    bodies = [{"prompt": "shared start " + "ab" * i, "max_tokens": 20} for i in range(40)]
    alone = [json.loads(post(server, b)[1])["choices"][0] for b in bodies]
    with ThreadPoolExecutor(40) as pool:
        together = list(pool.map(lambda b: post(server, b | {"stream": True}), bodies))
    for expected, (status, body) in zip(alone, together, strict=True):
        choices = streamed(body)
        assert status == 200
        assert "".join(c["text"] for c in choices) == expected["text"]
        assert choices[-1]["finish_reason"] == expected["finish_reason"]


def test_chat_reports_usage_and_reuses_the_cached_prefix(server):
    body = {"messages": [{"role": "user", "content": "héllo"}], "max_tokens": 5}
    first, second = (json.loads(post(server, body, "/v1/chat/completions")[1]) for _ in range(2))
    assert first["choices"][0]["message"] == second["choices"][0]["message"]
    assert first["usage"]["completion_tokens"] <= 5
    assert first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


def test_text_is_what_the_engine_produces_without_a_server(server):
    prompt = server.text.encode("compare me")
    run = make_engine().run([Request(0, prompt, 20, stop_tokens=server.text.stop_tokens)])
    reply = json.loads(post(server, {"prompt": "compare me", "max_tokens": 20})[1])
    tokens = run.requests[0].output
    assert reply["choices"][0]["text"] == "".join(server.text.pieces(tokens))
    assert reply["usage"]["completion_tokens"] == len(tokens)


def test_generation_ends_at_a_stop_token(server):
    body = {"prompt": "stop", "max_tokens": 8}
    free = list(server.serving.submit(server.text.encode("stop"), 8))
    assert json.loads(post(server, body)[1])["choices"][0]["finish_reason"] == "length"
    server.text.stop_tokens = frozenset({free[2]})
    for _ in range(2):  # the second time, the prompt comes from the prefix cache
        reply = json.loads(post(server, body)[1])
        assert reply["choices"][0]["finish_reason"] == "stop"
        assert reply["usage"]["completion_tokens"] == free.index(free[2]) + 1


def test_text_hides_special_tokens_and_waits_for_whole_characters():
    text = byte_text()
    first, second = text.encode("é")  # one character, two tokens
    end = text.tokenizer.token_to_id("<|im_end|>")
    assert list(text.pieces([*text.encode("a"), first, second, end])) == ["a", "é"]


def test_a_seed_makes_sampling_repeatable(server):
    def text(seed: int) -> str:
        body = {"prompt": "x", "max_tokens": 20, "temperature": 1.5, "top_p": 0.9, "seed": seed}
        return json.loads(post(server, body)[1])["choices"][0]["text"]

    assert text(1) == text(1)
    assert len({text(seed) for seed in range(5)}) > 1


def test_disconnecting_frees_the_memory(server):
    # Long enough that it cannot finish by itself before the client is noticed to be gone.
    body = json.dumps({"prompt": "x", "max_tokens": 700, "stream": True})
    connection = http.client.HTTPConnection(*server.server_address, timeout=30)
    connection.request("POST", "/v1/completions", body)
    response = connection.getresponse()
    response.read(1)
    response.close()
    connection.close()
    wait_until_idle(server.serving)
    engine = server.serving.engine
    assert engine.cache.allocator.num_free == BLOCKS
    assert not engine.cache._keys
    assert post(server, {"prompt": "still alive", "max_tokens": 1})[0] == 200


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        {"prompt": ""},
        {"prompt": "x", "max_tokens": -1},
        {"prompt": "x", "max_tokens": 10_000},  # can never fit in the KV cache
        {"prompt": "x", "temperature": -1},
        {"prompt": "x", "top_p": "high"},
        {"prompt": "x", "n": 2},
        {"prompt": "x", "echo": True, "stream": True},
        {"prompt": ["x", "y"]},
        {"prompt": [["x"]]},
        {"prompt": "x", "max_tokens": 0},
        {"prompt": "x", "stop": 5},
        {"prompt": "x", "stop": ["end", ""]},
        {"prompt": "x", "stop": ["x"] * 17},
        {"prompt": "x", "logprobs": 21},
        {"prompt": "x", "logprobs": True},  # that is how a chat says it
        {"prompt": "\ud800"},  # half a character
        {"prompt": "x", "stream": True, "answer_so_far": "\ud800"},
        {"prompt": "x", "response_format": "json_schema"},
        {"prompt": "x", "stream": True, "stream_options": "include_usage"},
        "[" * 200_000,
        " " * (9 * 2**20),
    ],
)
def test_bad_requests_are_refused(server, body):
    status, reply = post(server, body)
    assert status == 400 and json.loads(reply)["error"]["message"]


def test_the_answer_about_an_unknown_path_arrives_after_a_long_body(server):
    for _ in range(5):  # an unread body resets the connection, sometimes before the answer is read
        assert post(server, json.dumps({"input": "x" * 7_000_000}), "/v1/embeddings")[0] == 404


def test_a_body_that_is_too_long_is_read_to_its_end_also_in_small_pieces():
    """Each read was counted as a full one. On a busy machine many are not, and what was left
    unread reset the connection before the answer had arrived."""

    class Pieces(io.BytesIO):
        def read1(self, size: int = -1) -> bytes:
            return super().read1(min(size, 20_000))

    handler = JsonHandler.__new__(JsonHandler)
    handler.rfile = Pieces(bytes(9 * 2**20))
    handler.headers = {"Content-Length": str(9 * 2**20)}
    with pytest.raises(BadRequest):
        handler.read_raw()
    assert not handler.rfile.read()


def test_a_server_that_is_leaving_says_so_and_then_takes_nothing_new(server):
    def health() -> int:
        connection = http.client.HTTPConnection(*server.server_address, timeout=30)
        connection.request("GET", "/health")
        return connection.getresponse().status

    ask = {"prompt": "x", "max_tokens": 1}
    assert health() == 200
    server.leaving = True  # routers may not know it yet, so requests are still welcome
    assert health() == 503 and post(server, ask)[0] == 200
    server.refusing = True
    assert health() == 503 and post(server, ask)[0] == 503


def test_the_first_event_of_a_chat_claims_no_tokens(server):
    """It only says who speaks. If it claimed the first token and the server died right after, the
    next one would leave the text of that token out."""
    chat = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 5, "ignore_eos": True}
    body = post(server, chat | {"stream": True, "answer_so_far": []}, "/v1/chat/completions")[1]
    reports = [event.split("\n")[0] for event in body.split("\n\n") if event.startswith(": ")]
    assert reports[0] == ": []"
    assert len([token for report in reports for token in json.loads(report[2:])]) == 5


def test_probabilities_are_those_of_the_model_and_not_of_the_rules(server):
    """With a single text allowed, the rules leave every token a probability of 1."""
    if server.serving.engine.scheduler.config.overlap:
        pytest.skip("overlapping steps cannot follow a schema")
    ask = {"prompt": "x", "structured_outputs": {"choice": ["yes"]}, "logprobs": 0}
    choice = json.loads(post(server, ask)[1])["choices"][0]
    assert choice["text"] == "yes" and max(choice["logprobs"]["token_logprobs"]) < -0.5


LEAVING = """
import time
from flux import web
web.NOTICE = 0.3
class Handler(web.JsonHandler):
    def do_GET(self):
        self.reply(503 if self.server.leaving else 200, {})
    def do_POST(self):
        self.read_raw()
        if self.server.refusing:
            return self.fail(503, "leaving")
        print("began", flush=True)
        time.sleep(2)
        self.reply(200, {"answer": "whole"})
server = web.HttpServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_until_told()
"""


def test_a_server_that_is_leaving_still_says_so_until_its_last_answer_is_done():
    source = f"import sys; sys.path.insert(0, {str(Path(web.__file__).parent.parent)!r})"
    command = [sys.executable, "-c", source + LEAVING]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        port = int(process.stdout.readline())

        def ask(method: str) -> tuple[int, str]:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request(method, "/", "{}")
            response = connection.getresponse()
            return response.status, response.read().decode()

        with ThreadPoolExecutor(1) as pool:
            slow = pool.submit(ask, "POST")
            assert process.stdout.readline() == "began\n"
            process.send_signal(signal.SIGTERM)
            time.sleep(1)  # the notice is over
            assert ask("GET")[0] == 503 and ask("POST")[0] == 503
            assert slow.result() == (200, '{"answer": "whole"}')
        assert process.wait(10) == 0
    finally:
        process.kill()
        process.wait()


def test_an_engine_failure_reaches_the_client(server):
    def broken(*args):
        raise MemoryError("out of memory")

    server.serving.engine.executor.launch = broken
    for _ in range(2):  # the request that hit it, and one that comes later
        status, reply = post(server, {"prompt": "x"})
        assert status == 500 and "engine" in json.loads(reply)["error"]["message"]
    connection = http.client.HTTPConnection(*server.server_address, timeout=30)
    connection.request("GET", "/health")
    assert connection.getresponse().status == 500


MODEL_DIR = os.environ.get("FLUX_TEST_MODEL")


USER = {"role": "user", "content": "What is 2+2? <b>é</b>"}
CALLED = {"name": "get_weather", "arguments": {"city": "Zürich", "days": 2}}
CALL = {"id": "x", "type": "function", "function": CALLED}


def check_chat_format(folder: str) -> Text:
    """The same tokens as Hugging Face makes of the same files."""
    official, text = transformers.AutoTokenizer.from_pretrained(folder), Text.load(Path(folder))

    def check(messages, tools=None, **options):
        expected = official.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False, **options
        )
        ids = official(expected, add_special_tokens=False)["input_ids"]
        assert text.chat_prompt(messages, tools or (), options) == ids

    system = {"role": "system", "content": "Be brief."}
    turns = [USER, {"role": "assistant", "content": "4"}, {"role": "user", "content": "Sure?"}]
    for messages in ([USER], turns, [system, USER]):
        check(messages)
        check(messages, enable_thinking=False)
    if text.can_call:
        result = {"role": "tool", "tool_call_id": "x", "content": '{"sky": "clear"}'}
        for before in ("", "Let me look."):
            asked = {"role": "assistant", "content": before, "tool_calls": [CALL, CALL]}
            check([USER], [WEATHER, TIME])
            check([system, USER, asked, result, result, USER], [WEATHER, TIME])
            check([USER, asked, result], [WEATHER, TIME])
        # OpenAI's clients send the arguments back as text.
        as_text = CALL | {"function": CALLED | {"arguments": json.dumps(CALLED["arguments"])}}
        asked = {"role": "assistant", "content": None, "tool_calls": [as_text]}
        same = {"role": "assistant", "content": "", "tool_calls": [CALL]}
        assert text.chat_prompt([USER, asked]) == text.chat_prompt([USER, same])
    assert text.prompt("Once") == official("Once")["input_ids"]
    return text


@pytest.mark.skipif(MODEL_DIR is None, reason="set FLUX_TEST_MODEL to the snapshot of a model")
def test_chat_format_of_a_real_model():
    assert check_chat_format(MODEL_DIR).stop_tokens


def write_snapshot(folder: Path, template: object = TEMPLATE, ends: object = (257, 258)) -> None:
    tokenizer = byte_tokenizer()
    begin = ("<|im_start|>", 256)
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<|im_start|> $A", special_tokens=[begin]
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": begin[0]}
    (folder / "tokenizer_config.json").write_text(json.dumps(config | {"chat_template": template}))
    (folder / "generation_config.json").write_text(json.dumps({"eos_token_id": ends}))


def test_chat_format_comes_from_the_files_of_the_model(tmp_path):
    write_snapshot(tmp_path)
    text = check_chat_format(tmp_path)
    assert text.can_call and text.stop_tokens == {257, 258}
    assert text.prompt("a")[0] == 256 and text.encode("a")[0] != 256
    (tmp_path / "generation_config.json").unlink()
    (tmp_path / "config.json").write_text('{"eos_token_id": 258, "vocab_size": 300}')
    text = Text.load(tmp_path)
    assert text.stop_tokens == {258}
    assert text.known([299]) == [299]  # the model may choose it, though it has no text
    with pytest.raises(BadRequest, match="does not exist"):
        text.known([300])
    without = tokenizers.Tokenizer(tokenizers.models.BPE(vocab={"a": 0}, merges=[]))
    assert not Text(without, [], TEMPLATE).can_call
    official = transformers.AutoTokenizer.from_pretrained(tmp_path)
    expected = official.apply_chat_template([USER], quick={"é": [1]}, tokenize=False)
    assert "é" in expected and "\n" in expected[-8:]
    rendered = text.template.render(messages=[USER], quick={"é": [1]}, **text.named)
    assert rendered == expected

    write_snapshot(tmp_path, [{"name": "default", "template": "{{ eos_token }}x"}], 257)
    text = Text.load(tmp_path)
    assert text.stop_tokens == {257} and text.chat_prompt([USER]) == text.encode("x")
    with pytest.raises(BadRequest, match="calls tools"):
        text.chat_prompt([USER], [TIME])
    (tmp_path / "chat_template.jinja").write_text("{% if %}")
    with pytest.raises(jinja2.TemplateError):
        Text.load(tmp_path)
    (tmp_path / "chat_template.jinja").write_text("{{ messages.append(1) }}")
    with pytest.raises(BadRequest, match="refuses"):  # a template cannot change anything
        Text.load(tmp_path).chat_prompt([USER])
    (tmp_path / "chat_template.jinja").unlink()
    write_snapshot(tmp_path, None)
    with pytest.raises(BadRequest, match="no chat format"):
        Text.load(tmp_path).chat_prompt([USER])


def test_what_a_chat_format_refuses_is_the_fault_of_the_client(server):
    late = [USER, {"role": "system", "content": "x"}]
    for body, reason in (
        ({"messages": late}, "must be first"),
        ({"messages": [USER], "chat_template_kwargs": {"tools": 1}}, "chat_template_kwargs"),
        ({"messages": [USER], "chat_template_kwargs": [1]}, "chat_template_kwargs"),
    ):
        status, reply = post(server, body, "/v1/chat/completions")
        assert status == 400 and reason in json.loads(reply)["error"]["message"]
    body = {"messages": [USER], "chat_template_kwargs": {"quick": True}, "max_tokens": 2}
    assert post(server, body, "/v1/chat/completions")[0] == 200


def test_a_schema_is_kept_over_http(server):
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer", "maximum": 9999}},
        "required": ["ok", "n"],
    }
    wanted = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    body = {"prompt": "hello", "max_tokens": 40, "temperature": 1.5, "response_format": wanted}
    overlapped = server.serving.engine.scheduler.config.overlap
    for seed in range(4):
        status, reply = post(server, body | {"seed": seed})
        if overlapped:
            assert status == 400 and "overlapping" in reply
            continue
        value = json.loads(json.loads(reply)["choices"][0]["text"])
        assert list(value) == ["ok", "n"] and value["n"] <= 9999


def test_an_answer_can_be_one_of_a_few_texts(server):
    texts = ["yes", "yes, please", "nö"]
    body = {"prompt": "?", "temperature": 1.5, "structured_outputs": {"choice": texts}}
    replies = [post(server, body | {"seed": seed}) for seed in range(24)]
    if server.serving.engine.scheduler.config.overlap:
        assert {status for status, _ in replies} == {400}
        return
    assert {json.loads(reply)["choices"][0]["text"] for _, reply in replies} == set(texts)
    other = {"response_format": {"type": "json_object"}}
    for wrong, reason in (
        ({"structured_outputs": {"choice": []}}, "one or more"),
        ({"structured_outputs": {"choice": ["a", 1]}}, "one or more"),
        ({"structured_outputs": {"regex": "a"}}, "one or more"),
        ({"structured_outputs": {"choice": ["\ud800"]}}, "not valid"),
        (other, "together"),
        ({"ignore_eos": True}, "ignore_eos"),
    ):
        status, reply = post(server, body | wrong)
        assert status == 400 and reason in json.loads(reply)["error"]["message"]


@pytest.mark.parametrize(
    "wanted, reason",
    [
        ({"type": "xml"}, "response_format"),
        ({"type": "json_schema"}, "response_format"),
        ({"type": "json_schema", "json_schema": {"schema": {"multipleOf": 2}}}, "multipleOf"),
        ({"type": "json_schema", "json_schema": {"schema": {"enum": 5}}}, "not valid"),
        ({"type": "json_schema", "json_schema": {"schema": [1]}}, "not supported"),
    ],
)
def test_bad_schemas_are_refused_with_a_reason(server, wanted, reason):
    status, reply = post(server, {"prompt": "x", "response_format": wanted})
    assert status == 400 and reason in reply


def test_only_the_latest_schemas_are_kept():
    text = byte_text()
    formats = Formats(text, VOCAB, torch.device("cpu"))
    schemas = [{"const": i} for i in range(Formats.KEEP + 1)]

    def rules(schema: object) -> object:
        wanted = {"type": "json_schema", "json_schema": {"schema": schema}}
        return formats.guide(wanted, 1).rules

    first = rules(schemas[0])
    assert rules(schemas[0]) is first  # not compiled again
    for schema in schemas[1:]:
        rules(schema)
    assert len(formats.rules) == Formats.KEEP
    assert rules(schemas[0]) is not first


@pytest.mark.skipif(not MODEL_DIR, reason="needs the tokenizer of a real model")
def test_the_bytes_of_every_token_of_a_real_tokenizer():
    tokenizer = tokenizers.Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
    found = token_bytes(tokenizer, tokenizer.get_vocab_size() + 5)
    assert found[-5:] == [None] * 5
    added = tokenizer.get_added_tokens_decoder()
    marks = {tokenizer.token_to_id(token): mark for token, mark in MARKS.items()}
    # Bytes that never occur in UTF-8 stand for the marks, and for no other token.
    assert {i: data for i, data in enumerate(found) if data and max(data) >= 0xFE} == marks
    for i, data in enumerate(found[:-5]):
        if i in added:
            assert i in marks or data is None
        elif data is None:
            assert "\ufffd" in tokenizer.decode([i])
        else:
            assert tokenizer.decode([i]) == data.decode(errors="replace")


def ask_for_tools(server, **body) -> tuple[int, str]:
    messages = [{"role": "user", "content": "Weather?"}]
    body = {"messages": messages, "tools": [WEATHER, TIME], "max_tokens": 160, **body}
    return post(server, body, path="/v1/chat/completions")


@pytest.fixture
def plain_server(server):
    if server.serving.engine.scheduler.config.overlap:
        pytest.skip("overlapping steps cannot follow a schema")
    return server


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time.now"}}]
)
def test_required_calls_match_the_schema_of_their_function(plain_server, choice):
    """The model is untrained, so nothing but the grammar can bring these about."""
    seen = set()
    for seed in range(6):
        status, reply = ask_for_tools(plain_server, tool_choice=choice, seed=seed, temperature=1.5)
        (choice_,) = json.loads(reply)["choices"]
        message = choice_["message"]
        assert status == 200 and message["content"] is None
        for call in message["tool_calls"]:
            name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
            seen.add(name)
            if name == "get_weather":
                assert list(arguments) == ["city", "days"]
                assert len(arguments["city"]) <= 6 and arguments["days"] in (1, 2, 3)
            else:
                assert name == "time.now" and arguments == {}
        assert choice_["finish_reason"] in ("tool_calls", "length")
    assert seen == ({"get_weather", "time.now"} if choice == "required" else {"time.now"})


def test_streamed_calls_are_the_same_as_whole_ones(plain_server):
    most = 0
    for seed in range(8):
        body = {"tool_choice": "required", "seed": seed, "temperature": 1.0}
        expected = json.loads(ask_for_tools(plain_server, **body)[1])["choices"][0]
        chunks = streamed(ask_for_tools(plain_server, **body, stream=True)[1])
        calls = [c["delta"]["tool_calls"][0] for c in chunks if "tool_calls" in c["delta"]]
        assert [c["function"] for c in calls] == [
            c["function"] for c in expected["message"]["tool_calls"]
        ]
        assert [c["index"] for c in calls] == list(range(len(calls)))
        assert chunks[-1]["finish_reason"] == expected["finish_reason"]
        assert not any(c["delta"].get("content") for c in chunks)
        most = max(most, len(calls))
    assert most > 1  # else the indexes prove nothing


def test_each_list_of_tools_has_its_own_rules(plain_server):
    for tool in (WEATHER, TIME, WEATHER):
        _, reply = ask_for_tools(plain_server, tools=[tool], tool_choice="required")
        calls = json.loads(reply)["choices"][0]["message"]["tool_calls"]
        assert {c["function"]["name"] for c in calls} == {tool["function"]["name"]}


def test_without_a_call_the_output_stays_free(plain_server):
    """An untrained model hardly ever writes the token that announces a call."""
    status, reply = ask_for_tools(plain_server, max_tokens=30)
    choice = json.loads(reply)["choices"][0]
    assert status == 200 and choice["message"]["content"] and "tool_calls" not in choice["message"]
    none = json.loads(ask_for_tools(plain_server, max_tokens=30, tool_choice="none")[1])
    plain = json.loads(ask_for_tools(plain_server, max_tokens=30, tools=None)[1])
    assert none["choices"] == plain["choices"]
    assert none["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"] < 200


def test_rules_begin_with_the_token_that_announces_a_call():
    text = byte_text()
    formats = Formats(text, VOCAB, torch.device("cpu"))
    prompt, begin = [1, 2, 3], text.tokenizer.token_to_id("<tool_call>")
    guide = formats.calls([TIME], required=False, prompt_tokens=3)
    said = text.encode("Let me see {]")
    assert guide.places([*prompt, *said], [], 99) == [None]
    assert guide.propose([*prompt, *said]) == ()
    # The guess that announces a call is still free. What comes after it is not.
    free, bound = guide.places([*prompt, *said], [begin], 99)
    assert free is None and bound[1] > 0 and bound[2] == 98
    tokens = [*prompt, *said, begin]
    forced = text.encode('\n{"name": "time.now", "arguments": {}}\n</tool_call>')
    assert list(guide.propose(tokens)) == forced
    assert guide.fitting(tokens, (forced[0], 5)) == (forced[0],)


@pytest.mark.parametrize(
    "body, reason",
    [
        ({"tools": {}}, None),  # empty, the same as none
        ({"tools": "x"}, "must be a list"),
        ({"tools": [{"type": "function"}]}, "and a function"),
        ({"tools": [{"type": "function", "function": {"name": 'a"b'}}]}, "needs a name"),
        ({"tools": [TIME, TIME]}, "two functions"),
        ({"tool_choice": "maybe"}, "tool_choice must be"),
        ({"tool_choice": {"type": "function", "function": {"name": "x"}}}, "not among"),
        ({"response_format": {"type": "json_object"}}, "cannot be used together"),
        ({"messages": [{"role": "assistant", "tool_calls": [{"function": {}}]}]}, "in JSON"),
        ({"messages": [{"role": "user", "content": None}]}, "only text"),
    ],
)
def test_bad_tools_are_refused_with_a_reason(plain_server, body, reason):
    status, reply = ask_for_tools(plain_server, **{"max_tokens": 4, **body})
    assert (status, True) == ((200, True) if reason is None else (400, reason in reply))


def test_unsupported_schemas_are_only_refused_for_strict_functions():
    def tool(**more) -> dict:
        unsupported = {"type": "object", "properties": {"a": {"multipleOf": 3}}}
        return {"type": "function", "function": {"name": "f", "parameters": unsupported, **more}}

    grammar = tools.calls_grammar([tool(), TIME])
    call = b'\xfe\n{"name": "f", "arguments": {"any": ["thing"]}}\n\xff'
    assert grammar.accepting[grammar.walk(1, call + b"\n" + call)]
    assert not grammar.walk(1, call.replace(b'{"any": ["thing"]}', b"[]"))
    assert not grammar.walk(1, b"<tool_call>")  # only the token itself will do
    with pytest.raises(Unsupported, match="multipleOf"):
        tools.calls_grammar([tool(strict=True)])


def test_only_complete_calls_are_read():
    text = '{"x": "é</tool_call><tool_call>"}'
    call = f'<tool_call>\n{{"name": "f", "arguments": {text}}}\n</tool_call>'
    (found,) = tools.read_calls("Hm.\n" + call)
    assert found["function"] == {"name": "f", "arguments": text}
    assert len(tools.read_calls(f"{call}\n{call}")) == 2
    assert tools.read_calls(call[:40]) == [] and len(tools.read_calls(call + call[:40])) == 1


def test_overlapping_servers_refuse_tools(server):
    status, reply = ask_for_tools(server, max_tokens=4)
    if server.serving.engine.scheduler.config.overlap:
        assert status == 400 and "overlapping" in reply
    else:
        assert status == 200


def test_text_and_calls_are_separated():
    call = ["<tool_call>", '\n{"name": "f", ', '"arguments": {}}', "\n", "</tool_call>"]
    *text, calls = tools.separate(iter(["Let", " me", *call, "\n", *call]))
    assert text == ["Let", " me"] and [c["function"]["name"] for c in calls] == ["f", "f"]
    assert list(tools.separate(iter(["a", *call[:2]]))) == ["a", []]  # cut off
    spelled = ["<", "tool_call", ">", "\n{}"]
    assert list(tools.separate(iter(spelled))) == spelled


def metrics_of(server) -> dict[str, float]:
    connection = http.client.HTTPConnection(*server.server_address, timeout=30)
    connection.request("GET", "/metrics")
    lines = connection.getresponse().read().decode().splitlines()
    values = [line.rsplit(" ", 1) for line in lines if not line.startswith("#")]
    return {name.removeprefix("flux_"): float(value) for name, value in values}


def test_metrics_add_up(server):
    before = metrics_of(server)
    assert (
        before["requests_running"] == before["requests_waiting"] == before["step_seconds_sum"] == 0
    )
    assert before["kv_blocks_free"] == before["kv_blocks"] == BLOCKS
    usage = Counter()
    for i in range(3):
        reply = json.loads(post(server, {"prompt": "the same words " * 3, "max_tokens": 5 + i})[1])
        usage.update({k: v for k, v in reply["usage"].items() if isinstance(v, int)})
        usage["cached"] += reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    wait_until_idle(server.serving)
    after = metrics_of(server)
    assert after["prompt_tokens_total"] == usage["prompt_tokens"]
    assert after["cached_prompt_tokens_total"] == usage["cached"] > 0
    assert after["output_tokens_total"] == usage["completion_tokens"]
    assert after['requests_total{reason="length"}'] + after['requests_total{reason="stop"}'] == 3
    assert after["time_to_first_token_seconds_count"] == 3
    assert after["time_between_tokens_seconds_count"] == usage["completion_tokens"] - 3
    buckets = [v for k, v in after.items() if k.startswith("time_to_first_token_seconds_bucket")]
    assert buckets == sorted(buckets) and buckets[-1] == 3
    assert 0 < after["time_to_first_token_seconds_sum"] < 30


def test_a_refused_request_gets_nothing_but_the_refusal(server):
    """A server with less memory cannot take over every answer."""
    body = {"prompt": "x" * 900, "max_tokens": 4 * BLOCKS, "stream": True}
    status, reply = post(server, body | {"answer_so_far": [1, 2, 3]})
    assert status == 400 and "message" in json.loads(reply)["error"]
    assert post(server, {"prompt": "x", "max_tokens": 1})[0] == 200


@pytest.mark.parametrize("ending", ["stop", "length"])
def test_any_part_of_an_answer_can_be_given(server, ending):
    """As a router does when another server wrote it and failed."""
    body = {"prompt": "a story", "max_tokens": 24, "temperature": 0.9, "stream": True}
    for seed in range(100):
        body["seed"] = seed
        plain = post(server, body)[1]
        if len(streamed(plain)) > 5 and streamed(plain)[-1]["finish_reason"] == ending:
            break
    assert not any(line.startswith(":") for line in plain.splitlines())
    reported = post(server, body | {"answer_so_far": []})[1]
    reports = [json.loads(x[2:]) for x in reported.splitlines() if x.startswith(": ")]
    tokens = [token for report in reports for token in report]
    assert len(tokens) > 5 and len(reports) == len(streamed(plain))
    wait_until_idle(server.serving)
    before = metrics_of(server)
    for given in range(len(tokens) + 1):
        again = post(server, body | {"answer_so_far": tokens[:given]})[1]
        assert [json.loads(x[2:]) for x in again.splitlines() if x.startswith(": ")] == reports
        events = "".join(f"{line}\n\n" for line in again.splitlines() if line.startswith("data"))
        assert streamed(events) == streamed(plain)
    wait_until_idle(server.serving)
    after = metrics_of(server)
    made = after["output_tokens_total"] - before["output_tokens_total"]
    assert made == sum(range(len(tokens) + 1))  # what was given is not counted as made here
    read, cached = (
        after[name] - before[name] for name in ("prompt_tokens_total", "cached_prompt_tokens_total")
    )
    assert cached <= read  # the given tokens may be cached too, but are not part of the prompt
    # Only the first of these gave a client its first token.
    name = "time_to_first_token_seconds_count"
    assert after[name] - before[name] == 1


def test_text_ends_before_the_first_end_however_it_is_cut():
    rng = random.Random(0)
    for _ in range(3000):
        whole = "".join(rng.choices("ab<", k=rng.randrange(1, 14)))
        ends = ["".join(rng.choices("ab<", k=rng.randrange(1, 5))) for _ in range(rng.randrange(4))]
        # Letter by letter, the first moment at which the text ends in one of them.
        expected, reached = whole, False
        for n in range(1, len(whole) + 1):
            if found := [end for end in ends if whole[:n].endswith(end)]:
                expected, reached = whole[: n - max(map(len, found))], True
                break
        cuts = sorted(rng.choices(range(len(whole) + 1), k=rng.randrange(6)))
        cuts = [0, *cuts, len(whole)]
        pieces = iter([whole[a:b] for a, b in itertools.pairwise(cuts)])
        text, so_far = Until(pieces, ends), ""
        for piece in text:
            assert piece
            so_far += piece
            assert expected.startswith(so_far)
        assert (so_far, text.reached) == (expected, reached)


def test_text_is_only_held_back_while_it_could_be_an_end():
    read = []

    def pieces():
        for piece in ("one\n", "\r", "two", "\n", "\nthree", "four", ["a call"]):
            read.append(piece)
            yield piece

    text = iter(Until(pieces(), ["\n\n", "never"]))
    assert [next(text), next(text), read[-1]] == ["one", "\n\r", "\r"]
    assert [*text] == ["two"] and read[-1] == "\nthree"
    assert [*Until(["n", ["a call"], "after"], ["never"])] == ["n", ["a call"]]


def test_a_client_can_switch_guesses_off(server, monkeypatch):
    submit, asked = server.serving.submit, []
    monkeypatch.setattr(
        server.serving, "submit", lambda *a, **o: asked.append(o["guess_ahead"]) or submit(*a, **o)
    )
    for more in ({}, {"guess_ahead": True}, {"guess_ahead": False}):
        assert post(server, {"prompt": "a story", "max_tokens": 2} | more)[0] == 200
    assert asked == [True, True, False]


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/chat/completions"])
def test_an_answer_ends_at_a_text(server, path):
    body = {"prompt": "a story", "max_tokens": 60, "ignore_eos": True, "temperature": 1.2}
    body |= {"messages": [{"role": "user", "content": "a story"}], "seed": 4}

    def ask(**more) -> tuple[str, str, int]:
        reply = json.loads(post(server, body | more, path)[1])
        choice = reply["choices"][0]
        text = choice["message"]["content"] if "message" in choice else choice["text"]
        return text, choice["finish_reason"], reply["usage"]["completion_tokens"]

    whole, reason, made = ask()
    assert reason == "length" and made == 60
    end = whole[20:23]
    assert end.isprintable() and len(end) == 3
    text, reason, made = ask(stop=end)
    assert text == whole[: whole.index(end)] and reason == "stop" and made < 60
    assert ask(stop=["never", end]) == (text, reason, made)
    assert ask(stop=[]) == ask(stop=None) == ask(stop="never") == (whole, "length", 60)
    wait_until_idle(server.serving)  # although nobody read the answer to its end
    options = {"stream": True, "stop": end, "stream_options": {"include_usage": True}}
    events = events_of(post(server, body | options, path)[1])
    parts = [e["choices"][0] for e in events[:-1]]
    said = "".join(p.get("text") or p.get("delta", {}).get("content") or "" for p in parts)
    assert said == text and parts[-1]["finish_reason"] == "stop"
    assert events[-1]["choices"] == [] and events[-1]["usage"]["completion_tokens"] == made


def test_logprobs_are_those_of_the_model(server):
    body = {"prompt": "a story", "max_tokens": 30, "ignore_eos": True, "temperature": 1.5}
    body |= {"seed": 1, "top_p": 0.9}
    plain = json.loads(post(server, body)[1])
    assert "logprobs" not in plain["choices"][0]
    reply = json.loads(post(server, body | {"logprobs": 3})[1])
    assert reply["choices"][0]["text"] == plain["choices"][0]["text"]
    found = reply["choices"][0]["logprobs"]
    reported = post(server, body | {"stream": True, "answer_so_far": []})[1]
    reports = [json.loads(x[2:]) for x in reported.splitlines() if x.startswith(": ")]
    output = [token for report in reports for token in report]
    prompt = server.text.prompt("a story")
    tokens = [*prompt, *output]
    with torch.inference_mode():
        logits = hf_model(replace(TINY, vocab_size=VOCAB))(torch.tensor([tokens])).logits[0]
    expected = logits.log_softmax(-1)[len(prompt) - 1 : -1]
    own = expected.gather(-1, torch.tensor(output)[:, None])[:, 0]
    assert found["token_logprobs"] == pytest.approx(own.tolist(), abs=1e-4)
    top = expected.topk(3)
    for row, values in zip(found["top_logprobs"], top.values, strict=True):
        assert [*row.values()] == pytest.approx(values.tolist(), abs=1e-4)
    # The same for a chat, whole and in events.
    chat = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 30, "ignore_eos": True}
    chat |= {"logprobs": True, "top_logprobs": 2, "temperature": 1.0, "seed": 3}
    path = "/v1/chat/completions"
    whole = json.loads(post(server, chat, path)[1])["choices"][0]["logprobs"]["content"]
    assert len(whole) == 30 and all(len(e["top_logprobs"]) == 2 for e in whole)
    assert all(e["logprob"] <= e["top_logprobs"][0]["logprob"] <= 0 for e in whole)
    names = [e["token"] for e in whole]
    assert any(name.startswith("bytes:\\x") for name in names)  # half a character
    special = {t.content for t in server.text.tokenizer.get_added_tokens_decoder().values()}
    data = b"".join(bytes(e["bytes"]) for e in whole if e["token"] not in special)
    said = json.loads(post(server, chat, path)[1])["choices"][0]["message"]["content"]
    assert said and data.decode(errors="replace").startswith(said)
    events = streamed(post(server, chat | {"stream": True}, path)[1])
    assert "logprobs" not in events[0]
    pieces = [entry for e in events[1:] for entry in e["logprobs"]["content"]]
    for a, b in zip(pieces, whole, strict=True):
        assert a["token"] == b["token"] and a["logprob"] == pytest.approx(b["logprob"], abs=1e-4)
    none = json.loads(post(server, chat | {"top_logprobs": 0}, path)[1])["choices"][0]["logprobs"]
    assert all(e["top_logprobs"] == [] for e in none["content"])


def test_a_prompt_can_be_judged(server):
    """What the usual programs for benchmarks do: which of these texts is the likeliest?"""
    prompt = [random.Random(1).randrange(256) for _ in range(200)]  # several steps of 64
    body = {"prompt": prompt, "max_tokens": 1, "logprobs": 2}
    post(server, body)  # so that most of it is cached
    replies = [
        json.loads(post(server, body | {"echo": True, "prompt": p})[1]) for p in (prompt, [prompt])
    ]
    first, second = (reply["choices"][0] for reply in replies)
    assert first == second
    assert replies[1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert replies[1]["usage"]["completion_tokens"] == 1
    found = first["logprobs"]
    assert first["text"].startswith(server.text.tokenizer.decode(prompt))
    assert len(found["tokens"]) == len(found["token_logprobs"]) == 201
    assert found["token_logprobs"][0] is None and found["top_logprobs"][0] == {}
    with torch.inference_mode():
        logits = hf_model(replace(TINY, vocab_size=VOCAB))(torch.tensor([prompt])).logits[0]
    expected = logits.log_softmax(-1)
    own = expected[:-1].gather(-1, torch.tensor(prompt[1:])[:, None])[:, 0]
    assert found["token_logprobs"][1:-1] == pytest.approx(own.tolist(), abs=1e-4)
    for row, values in zip(found["top_logprobs"][1:], expected.topk(2).values, strict=True):
        assert max(row.values()) == pytest.approx(values[0].item(), abs=1e-4)
    # Without probabilities it is only the text, and the cache is used again afterwards.
    reply = json.loads(post(server, body | {"echo": True, "logprobs": None})[1])
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 196
    plain = reply["choices"][0]
    assert plain["text"] == first["text"] and "logprobs" not in plain
    again = json.loads(post(server, body)[1])
    assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == 196


def test_a_value_on_a_bound_belongs_to_that_bucket():
    histogram = Histogram((1, 2))
    for value in (0.5, 1, 1.5, 2, 9):
        histogram.add(value)
    assert histogram.counts == [2, 2, 1]
    assert 'x_bucket{le="2"} 4' in list(write("histogram", "x", "", histogram))


def test_requests_arrive_when_they_are_submitted(server):
    """Otherwise every request looks as if it had waited since the server started."""
    clock = server.serving.engine.executor
    time.sleep(0.05)
    before = clock.now()
    stream = server.serving.submit([1, 2, 3], 2)
    assert 0 < before <= stream.request.arrival <= clock.now()
    assert len(list(stream)) == 2


def test_the_compiler_answers_from_its_own_process():
    compiler = Compiler()
    try:
        schema = {"type": "object", "properties": {"a": {"enum": ["é", 2]}}, "required": ["a"]}
        for kind, wanted in (("schema", schema), ("tools", [WEATHER, TIME])):
            there, here = compiler(kind, wanted), compile_now(kind, wanted)
            assert (there.table == here.table).all() and (there.distance == here.distance).all()
        with pytest.raises(Unsupported, match="multipleOf"):
            compiler("schema", {"multipleOf": 3})
        compiler.process.kill()
        compiler.process.wait()  # so that already the writing fails
        with pytest.raises(RuntimeError, match="died"):
            compiler("schema", schema)
        assert compiler("schema", schema).accepting.any()  # a new process took its place
    finally:
        compiler.close()


def test_the_compiler_ends_with_the_server():
    code = "from flux.compiler import Compiler; import os; c = Compiler(); c('schema', {}); "
    code += "print(c.process.pid, flush=True); os.kill(os.getpid(), 9)"
    path = os.pathsep.join(sys.path)
    server = subprocess.run(
        [sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": path}, stdout=subprocess.PIPE
    )
    deadline = time.time() + 10
    while True:
        try:
            os.kill(int(server.stdout), 0)  # only asks whether it is there
        except ProcessLookupError:
            break
        assert time.time() < deadline
        time.sleep(0.02)


def test_a_schema_is_compiled_once_and_holds_up_only_those_who_need_it():
    proceed, compiled = threading.Event(), []

    def slow(kind: str, wanted: object) -> Grammar:
        compiled.append(wanted)
        if wanted == {"const": "slow"}:
            assert proceed.wait(10)
        if wanted == {"const": "dies"} and compiled.count(wanted) == 1:
            raise RuntimeError
        return compile_now(kind, wanted)

    formats = Formats(byte_text(), VOCAB, torch.device("cpu"), slow)
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(formats.get, "schema", {"const": "slow"}) for _ in range(3)]
        assert formats.get("schema", {"const": 1}) is formats.get("schema", {"const": 1})
        assert not any(job.done() for job in waiting)
        proceed.set()
        assert len({job.result() for job in waiting}) == 1
    for _ in range(2):  # a refusal is remembered
        with pytest.raises(BadRequest, match="multipleOf"):
            formats.get("schema", {"multipleOf": 3})
    with pytest.raises(BadRequest, match="could not be compiled"):
        formats.get("schema", {"const": "dies"})
    assert formats.get("schema", {"const": "dies"})  # that is not
    assert [compiled.count(w) for w in ({"const": "slow"}, {"const": 1}, {"multipleOf": 3})] == [
        1,
        1,
        1,
    ]
