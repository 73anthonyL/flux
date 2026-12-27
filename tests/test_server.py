"""The HTTP server, over real sockets, with a tiny random model and a byte-level tokenizer."""

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch
from test_model import TINY, hf_model

from flux.engine import Engine
from flux.executor import TorchExecutor
from flux.kv_cache import KVCache
from flux.model import Qwen2
from flux.scheduler import Request, SchedulerConfig

tokenizers = pytest.importorskip("tokenizers")
from flux import tools  # noqa: E402
from flux.compiler import Compiler, compile_now  # noqa: E402
from flux.constrain import MARKS, token_bytes  # noqa: E402
from flux.grammar import Grammar  # noqa: E402
from flux.monitor import Histogram, write  # noqa: E402
from flux.patterns import Unsupported  # noqa: E402
from flux.server import Formats, HttpServer, Serving, Text, make_handler  # noqa: E402
from flux.web import BadRequest  # noqa: E402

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


def make_engine(overlap: bool = False) -> Engine:
    config = replace(TINY, vocab_size=VOCAB)
    model = Qwen2(config, dict(hf_model(config).state_dict()))
    settings = SchedulerConfig(max_running=16, max_step_tokens=64, overlap=overlap)
    return Engine(TorchExecutor(model, BLOCKS, 4), KVCache(BLOCKS, 4), settings)


@pytest.fixture(params=[False, True], ids=["in turn", "overlapped"])
def server(request):
    text = Text(byte_tokenizer())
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


def streamed(body: str) -> list[dict]:
    events = [line.removeprefix("data: ") for line in body.split("\n\n") if line]
    assert events[-1] == "[DONE]"
    return [json.loads(e)["choices"][0] for e in events[:-1]]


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
    text = Text(byte_tokenizer())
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
    ],
)
def test_bad_requests_are_refused(server, body):
    status, reply = post(server, body)
    assert status == 400 and json.loads(reply)["error"]["message"]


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


@pytest.mark.skipif(MODEL_DIR is None, reason="set FLUX_TEST_MODEL to a Qwen2.5 snapshot directory")
def test_chat_format_matches_the_official_template():
    transformers = pytest.importorskip("transformers")
    official = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
    text = Text(tokenizers.Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json"))
    user = {"role": "user", "content": "What is 2+2? <b>é</b>"}
    turns = [user, {"role": "assistant", "content": "4"}, {"role": "user", "content": "Sure?"}]
    for messages in ([user], turns, [{"role": "system", "content": "Be brief."}, user]):
        expected = official.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        ids = official(expected, add_special_tokens=False)["input_ids"]
        assert text.chat_prompt(messages) == ids
    assert len(text.stop_tokens) == 2

    called = {"name": "get_weather", "arguments": {"city": "Zürich", "days": 2}}
    call = {"id": "x", "type": "function", "function": called}
    result = {"role": "tool", "tool_call_id": "x", "content": '{"sky": "clear"}'}
    for before in ("", "Let me look."):
        asked = {"role": "assistant", "content": before, "tool_calls": [call, call]}
        for messages in (
            [user],
            [{"role": "system", "content": "Be brief."}, user, asked, result, result, user],
            [user, asked, result],
        ):
            expected = official.apply_chat_template(
                messages, tools=[WEATHER, TIME], add_generation_prompt=True, tokenize=False
            )
            ids = official(expected, add_special_tokens=False)["input_ids"]
            assert text.chat_prompt(messages, [WEATHER, TIME]) == ids
    # OpenAI's clients send the arguments back as text.
    as_text = called | {"arguments": json.dumps(called["arguments"])}
    asked = {"role": "assistant", "content": None, "tool_calls": [call | {"function": as_text}]}
    same = {"role": "assistant", "content": "", "tool_calls": [call]}
    assert text.chat_prompt([user, asked]) == text.chat_prompt([user, same])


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
    text = Text(byte_tokenizer())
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
    text = Text(byte_tokenizer())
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

    formats = Formats(Text(byte_tokenizer()), VOCAB, torch.device("cpu"), slow)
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
