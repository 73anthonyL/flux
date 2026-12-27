"""The HTTP server, over real sockets, with a tiny random model and a byte-level tokenizer."""

import http.client
import json
import os
import threading
import time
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
from flux.constrain import token_bytes  # noqa: E402
from flux.server import Formats, HttpServer, Serving, Text, make_handler  # noqa: E402

BLOCKS = 200


def byte_tokenizer():
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    return tokenizer


def make_engine(overlap: bool = False) -> Engine:
    config = replace(TINY, vocab_size=259)
    model = Qwen2(config, dict(hf_model(config).state_dict()))
    settings = SchedulerConfig(max_running=16, max_step_tokens=64, overlap=overlap)
    return Engine(TorchExecutor(model, BLOCKS, 4), KVCache(BLOCKS, 4), settings)


@pytest.fixture(params=[False, True], ids=["in turn", "overlapped"])
def server(request):
    text = Text(byte_tokenizer())
    serving = Serving(make_engine(request.param))
    formats = Formats(text, 259, torch.device("cpu"))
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
    formats = Formats(text, 259, torch.device("cpu"))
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
    special = [i for i, data in enumerate(found[:-5]) if data is None]
    assert special == sorted(i for i, t in tokenizer.get_added_tokens_decoder().items())
    for i, data in enumerate(found[:-5]):
        if data is not None:
            assert tokenizer.decode([i]) == data.decode(errors="replace")
