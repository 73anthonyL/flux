"""The page on which visitors kill servers, with real processes."""

import http.client
import json
import signal
from dataclasses import replace

import pytest

pytest.importorskip("tokenizers")
from test_fleet import ask, free_port, start, wait_for  # noqa: E402
from test_model import TINY, hf_model  # noqa: E402
from test_server import VOCAB, write_snapshot  # noqa: E402


def test_an_answer_survives_a_visitor_who_kills_its_server(tmp_path):
    hf_model(replace(TINY, vocab_size=VOCAB)).save_pretrained(tmp_path)
    write_snapshot(tmp_path)
    port = free_port()
    options = ["--model", str(tmp_path), "--device", "cpu", "--kv-gb", "0.05"]
    demo = start("flux.demo", port, "--servers", "2", "--most-tokens", "3000", *options)

    def servers() -> list[dict]:
        try:
            return json.loads(ask(port, "/state")[1])["servers"]
        except OSError:
            return []

    try:
        wait_for(lambda: servers() and all(s["up"] and s["now"] for s in servers()))
        assert "<title>flux" in ask(port, "/")[1]
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        body = {"prompt": "x", "max_tokens": 2000, "ignore_eos": True, "seed": 1, "temperature": 1}
        connection.request("POST", "/v1/completions", json.dumps(body | {"stream": True}))
        response = connection.getresponse()
        lines = [response.readline().decode() for _ in range(20)]
        assert lines[0].startswith(": worker 127.0.0.1:")
        first = lines[0].split()[-1]
        writing = [s["address"] for s in servers()].index(first)
        assert ask(port, f"/kill/{writing}", {"x": 1})[0] == 200
        assert ask(port, f"/kill/{1 - writing}", {"x": 1})[0] in (409, 429)  # one has to stay
        assert ask(port, "/kill/2", {"x": 1})[0] == 404

        rest = response.read().decode()
        workers = [line.split()[-1] for line in rest.split("\n") if line.startswith(": worker")]
        assert workers == [servers()[1 - writing]["address"]]
        assert rest.endswith("data: [DONE]\n\n")
        events = [
            json.loads(line[6:])["choices"][0]["text"]
            for line in ("".join(lines) + rest).split("\n")
            if line.startswith("data: {")
        ]
        alone = json.loads(ask(port, "/v1/completions", body)[1])
        assert "".join(events) == alone["choices"][0]["text"]

        wait_for(lambda: all(s["up"] for s in servers()))  # it was started again
        assert servers()[writing]["starts"] == 2
        assert ask(port, "/crowd", {"x": 1})[0] == 200
        wait_for(lambda: json.loads(ask(port, "/state")[1])["crowd"] == 0)
        assert ask(port, "/v1/completions", {"prompt": "x", "max_tokens": 3001})[0] == 400
        demo.send_signal(signal.SIGTERM)
        assert demo.wait(30) == 0
    finally:
        if demo.poll() is None:
            demo.send_signal(signal.SIGTERM)  # so that it ends its servers too
            demo.wait(30)
