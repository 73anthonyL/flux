"""Routing between several workers: the choice itself, in simulation, and over HTTP."""

import http.client
import json
import threading
import time
from collections import Counter

import numpy as np
import pytest
from test_model import TINY

from flux.cluster import simulate
from flux.cost_model import CostModel, Hardware
from flux.engine import Engine
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.router import TRIES, Fleet, make_handler, prompt_keys
from flux.routing import Router, Routing, prefix_keys
from flux.scheduler import Request, SchedulerConfig
from flux.web import HttpServer, JsonHandler

SIZE = 4


def make_router(workers=2, routing=Routing.LEAST_WORK, **options) -> Router:
    return Router(workers, routing, key_tokens=SIZE, **{"answering_tokens": 2, **options})


def send(router: Router, id: int, tokens: list[int]) -> int | None:
    return router.choose(id, prefix_keys(tokens, SIZE), len(tokens))


def test_a_key_stands_for_everything_before_it():
    a, b = prefix_keys([1, 2, 3, 4, 5, 6, 7, 8, 9], SIZE), prefix_keys([9, 2, 3, 4, 5, 6, 7, 8], 4)
    assert len(a) == 2 and a[1] != b[1]
    assert prefix_keys(b"abcdefgh", SIZE)[0] == prefix_keys(b"abcdxxxx", SIZE)[0]


def test_each_routing_does_what_it_says():
    robin = make_router(3, Routing.ROUND_ROBIN)
    assert [send(robin, i, [i] * 8) for i in range(5)] == [0, 1, 2, 0, 1]

    fewest = make_router(3, Routing.FEWEST)
    assert [send(fewest, i, [i] * 8) for i in range(3)] == [0, 1, 2]
    fewest.finished(1, 1)
    assert send(fewest, 3, [3] * 8) == 1

    prefix = make_router(2, Routing.PREFIX)
    assert [send(prefix, i, [7] * 8 + [i] * 4) for i in range(4)] == [0, 0, 0, 0]
    assert send(prefix, 4, [8] * 8) == 1  # nobody knows it, and worker 1 has nothing to do
    assert send(prefix, 5, [9] * 8) == 1  # still 1 request against 4


def test_least_work_weighs_the_cache_against_the_queue():
    router = make_router()
    shared = [7] * 40
    assert send(router, 0, shared) == 0
    # 40 tokens wait at worker 0, and the new prompt would add 4 there but 44 at worker 1.
    assert send(router, 1, shared + [1] * 4) in (0, 1)
    router = make_router()
    assert send(router, 0, shared) == 0
    router.answering(0, 0)
    assert send(router, 1, shared + [1] * 4) == 0  # 2 for the answer and 4 new, against 44
    assert send(router, 2, [8] * 100) == 1
    assert send(router, 3, shared + [2] * 4) == 0
    # Once enough waits at worker 0, computing the prefix again elsewhere is faster.
    router.finished(1, 2)
    assert send(router, 4, shared + [3] * 60) == 0  # 2 + 4 + 4 waiting and 60 new, against 100
    assert send(router, 5, shared + [4] * 4) == 1  # 70 waiting and 4 new, against 44


def test_a_request_that_is_being_answered_counts_as_a_little_work():
    router = make_router(answering_tokens=10)
    assert send(router, 0, [1] * 12) == 0
    router.answering(0, 0)
    # From now on worker 0 has work worth 10 tokens. Worker 1 has 0, then 3, then 6, then 9.
    assert [send(router, i, [i] * 3) for i in range(1, 5)] == [1, 1, 1, 1]
    assert send(router, 5, [5] * 3) == 0  # 10 against 12


def test_a_prefix_that_is_used_again_stays_remembered():
    router = make_router(1, cache_tokens=16)
    a, b, c = ([i] * 8 for i in range(3))
    for i, prompt in enumerate([a, b, a, c]):  # each has two keys, and four fit
        send(router, i, prompt)
    worker = router.workers[0]
    assert [worker.cached(prefix_keys(p, SIZE)) for p in (a, b, c)] == [2, 0, 2]


def test_the_router_learns_nothing_from_the_future():
    requests, learned = traffic(120), []

    class Spy(Router):
        def answering(self, chosen, request_id):
            learned.append((len(self.sent), requests[request_id].token_times[0]))
            super().answering(chosen, request_id)

        def choose(self, request_id, keys, tokens):
            self.sent.append(request_id)
            return super().choose(request_id, keys, tokens)

    spy = Spy(2, key_tokens=SIZE)
    spy.sent = []
    simulate(engines(2), spy, requests)
    # What it learns before it places request n must have happened when request n arrived.
    assert len(learned) > 50
    assert all(first <= requests[n].arrival for n, first in learned)


def test_the_router_forgets_what_a_worker_must_have_evicted():
    router = make_router(1, cache_tokens=16)  # four keys
    a, b = prefix_keys([1] * 12, SIZE), prefix_keys([2] * 12, SIZE)
    router.choose(0, a, 12)
    router.choose(1, b, 12)
    worker = router.workers[0]
    # The start of the older prompt is what is left of it, since only a start can be reused.
    assert worker.cached(b) == 3 and worker.cached(a) == 1 and len(worker.keys) == 4


def test_workers_that_are_down_get_nothing():
    router = make_router(2)
    prompt = [5] * 40
    assert send(router, 0, prompt) == 0
    router.finished(0, 0)
    router.set_up(0, False)
    assert send(router, 1, prompt) == 1
    router.finished(1, 1)
    router.set_up(1, False)
    assert send(router, 2, prompt) is None
    router.set_up(0, True)
    assert not router.workers[0].keys  # it may be a new process with an empty cache
    router.set_up(1, True)
    router.set_up(1, True)
    assert send(router, 3, prompt) in (0, 1)


def engines(count: int, blocks: int = 4096) -> list[Engine]:
    cost = CostModel(
        TINY, Hardware(compute=1e9, memory=1e8, step_overhead=1e-3, chunk_overhead=0.0)
    )
    return [Engine(SimExecutor(cost), KVCache(blocks, 4), SchedulerConfig()) for _ in range(count)]


def traffic(count: int, seed: int = 0) -> list[Request]:
    """Prompts that start with one of five texts."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(1000, size=(5, 60)).tolist()
    arrivals = np.cumsum(rng.exponential(0.01, count))
    return [
        Request(
            i,
            starts[rng.integers(5)] + rng.integers(1000, size=int(rng.integers(1, 30))).tolist(),
            int(rng.integers(1, 20)),
            arrival=float(at),
        )
        for i, at in enumerate(arrivals)
    ]


def test_one_simulated_worker_is_the_same_as_no_router():
    (run,) = simulate(engines(1), make_router(1), traffic(80))
    (engine,) = engines(1)
    alone = engine.run(traffic(80))
    assert {r.id: r.token_times for r in run.requests} == {
        r.id: r.token_times for r in alone.requests
    }


@pytest.mark.parametrize("routing", [*Routing])
def test_every_request_is_served_once(routing):
    router = make_router(3, routing)
    runs = simulate(engines(3), router, traffic(200))
    served = [r for run in runs for r in run.requests]
    assert sorted(r.id for r in served) == list(range(200))
    assert all(len(r.output) == r.max_new_tokens for r in served)
    assert all(run.requests for run in runs) or routing is Routing.PREFIX


def test_least_work_reuses_more_than_taking_turns():
    cached = {}
    for routing in (Routing.ROUND_ROBIN, Routing.LEAST_WORK):
        runs = simulate(engines(3), make_router(3, routing), traffic(200))
        cached[routing] = sum(r.cached_tokens for run in runs for r in run.requests)
    assert cached[Routing.LEAST_WORK] > 1.02 * cached[Routing.ROUND_ROBIN]


class FakeWorker:
    """Answers with its name, or misbehaves in the way it is told to."""

    def __init__(self) -> None:
        self.mood, self.healthy = "fine", True
        self.seen: list[dict] = []
        self.proceed, self.gone = threading.Event(), threading.Event()
        worker = self

        class Handler(JsonHandler):
            def do_GET(self) -> None:
                self.reply(200 if worker.healthy else 500, {})

            def do_POST(self) -> None:
                worker.seen.append(self.parse(self.read_raw()))
                match worker.mood:
                    case "fine":
                        self.reply(200, {"worker": worker.address})
                    case "refuses":
                        self.fail(400, "no")
                    case "fails":
                        self.fail(500, "broken")
                    case "hangs up":
                        self.connection.close()
                    case "stops halfway":
                        self.send_response(200)
                        self.send_header("Content-Length", "100")
                        self.end_headers()
                        self.wfile.write(b"beginning")
                    case "streams again" | "streams a bit" | "streams else" | "streams less":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        words = ["a", "b", "c", "d"]
                        if worker.mood == "streams else":
                            words[1] = "x"
                        count = {"streams a bit": 2, "streams less": 1}.get(worker.mood, 4)
                        for word in words[:count]:
                            event = {"id": worker.address, "choices": [word]}
                            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        if worker.mood == "streams a bit":
                            self.wfile.write(b'data: {"id": "x", "cho')  # it dies here
                        else:
                            self.wfile.write(b"data: [DONE]\n\n")
                    case "streams":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(b"data: 1\n\n")
                        worker.proceed.wait(10)
                        try:
                            for _ in range(200):
                                self.wfile.write(b"data: 2\n\n")
                                time.sleep(0.005)
                        except ConnectionError:
                            worker.gone.set()

        self.server = HttpServer(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Front:
    """The router over HTTP, in front of the given workers."""

    def __init__(self, addresses: list[str], **options) -> None:
        self.fleet = Fleet(addresses, **{"routing": Routing.LEAST_WORK, **options})
        self.server = HttpServer(("127.0.0.1", 0), make_handler(self.fleet, patience=5))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def open(self, body: dict, path: str = "/v1/completions", method: str = "POST"):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=20)
        connection.request(method, path, json.dumps(body))
        return connection, connection.getresponse()

    def ask(self, *what) -> tuple[int, str, str | None]:
        _, response = self.open(*what)
        return response.status, response.read().decode(), response.headers["X-Flux-Worker"]

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.fleet.close()


@pytest.fixture
def workers():
    workers = [FakeWorker() for _ in range(3)]
    yield workers
    for worker in workers:
        worker.stop()


@pytest.fixture
def front(workers):
    # Checks happen only when a test asks for one.
    front = Front([worker.address for worker in workers], check_every=1000)
    yield front
    front.stop()


def busy(front: Front) -> int:
    return sum(worker["unfinished"] for worker in front.fleet.state())


def wait_for(condition) -> None:
    deadline = time.time() + 10
    while not condition():
        assert time.time() < deadline
        time.sleep(0.01)


def test_prompts_that_start_alike_go_to_the_same_worker(front, workers):
    texts = {c: c * 3000 for c in "abc"}
    chosen = {c: front.ask({"prompt": text})[2] for c, text in texts.items()}
    assert len(set(chosen.values())) == 3
    for c in "cabbac":
        assert front.ask({"prompt": texts[c] + "and more"})[2] == chosen[c]
    messages = [{"role": "system", "content": "x" * 3000}, {"role": "user", "content": "hi"}]
    first = front.ask({"messages": messages}, "/v1/chat/completions")[2]
    messages[1]["content"] = "bye"
    assert front.ask({"messages": messages}, "/v1/chat/completions")[2] == first
    wait_for(lambda: busy(front) == 0)


def test_prompt_sizes_are_estimated_in_tokens():
    assert prompt_keys({"prompt": [5] * 130}, 64) == (prefix_keys([5] * 130, 64), 130)
    keys, tokens = prompt_keys({"prompt": "word" * 128}, 64)
    assert len(keys) == 2 and tokens == 128
    a, _ = prompt_keys({"messages": ["x" * 999], "tools": ["a" * 999]}, 64)
    b, _ = prompt_keys({"messages": ["x" * 999], "tools": ["b" * 999]}, 64)
    assert a[0] != b[0]


@pytest.mark.parametrize("mood", ["fails", "hangs up"])
def test_another_worker_takes_over(front, workers, mood):
    workers[0].mood = mood
    replies = [front.ask({"prompt": str(i) * 500}) for i in range(4)]
    assert [status for status, *_ in replies] == [200] * 4
    assert len(workers[0].seen) == 1  # after that it counted as down
    metrics = front.ask({}, "/metrics", "GET")[1]
    assert f'flux_router_worker_up{{worker="{workers[0].address}"}} 0' in metrics
    assert f'flux_router_failures_total{{worker="{workers[0].address}"}} 1' in metrics
    assert sum(front.fleet.sent) == 5  # one of the four was sent twice
    assert Counter(worker["up"] for worker in front.fleet.state()) == {True: 2, False: 1}
    workers[0].mood = "fine"
    front.fleet.check()
    assert all(worker["up"] for worker in front.fleet.state())
    wait_for(lambda: busy(front) == 0)


def test_a_worker_that_is_gone_is_skipped(front, workers):
    workers[0].stop()
    workers[1].stop()
    assert front.ask({"prompt": "x"})[2] == workers[2].address
    assert front.ask({}, "/health", "GET")[0] == 200
    workers[2].healthy = False
    front.fleet.check()
    assert front.ask({"prompt": "x"})[0] == front.ask({}, "/health", "GET")[0] == 503
    assert len(workers[2].seen) == 1


def test_one_request_cannot_take_down_every_worker(front, workers):
    for worker in workers:
        worker.mood = "hangs up"
    assert front.ask({"prompt": "poison"})[0] == 503
    assert sum(len(worker.seen) for worker in workers) == TRIES < len(workers)


def test_a_refusal_is_the_answer(front, workers):
    for worker in workers:
        worker.mood = "refuses"
    status, text, _ = front.ask({"prompt": "x"})
    assert status == 400 and "no" in text
    assert sum(len(worker.seen) for worker in workers) == 1
    assert all(worker["up"] for worker in front.fleet.state())


def test_a_whole_answer_that_breaks_off_is_asked_for_again(front, workers):
    workers[0].mood = "stops halfway"
    status, answer, worker = front.ask({"prompt": "x"})
    assert status == 200 and json.loads(answer) == {"worker": worker}
    assert len(workers[0].seen) == 1 and not front.fleet.state()[0]["up"]


def words_of(text: str) -> list[str]:
    events = [line.removeprefix("data: ") for line in text.split("\n\n") if line]
    return [e if e == "[DONE]" else json.loads(e)["choices"][0] for e in events]


def test_another_worker_goes_on_with_a_stream(front, workers):
    workers[0].mood = "streams a bit"
    workers[1].mood = workers[2].mood = "streams again"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["a", "b", "c", "d", "[DONE]"]
    (first,), (second,) = [worker.seen for worker in workers if worker.seen]
    assert first == second and isinstance(first["seed"], int)  # both write the same
    wait_for(lambda: busy(front) == 0)


@pytest.mark.parametrize("mood", ["streams else", "streams less"])
def test_a_stream_ends_if_the_other_worker_writes_something_else(front, workers, mood):
    workers[0].mood = "streams a bit"
    workers[1].mood = workers[2].mood = mood
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["a", "b"]  # without [DONE], the client knows that it is not whole


def test_streams_are_not_started_again_forever(front, workers):
    for worker in workers:
        worker.mood = "streams a bit"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["a", "b"]
    assert sum(len(worker.seen) for worker in workers) == TRIES


def test_a_seed_is_kept(front, workers):
    front.ask({"prompt": "x", "seed": 0})
    assert [worker.seen for worker in workers if worker.seen] == [[{"prompt": "x", "seed": 0}]]


def test_pieces_arrive_while_the_worker_still_writes(front, workers):
    for worker in workers:
        worker.mood = "streams"
    connection, response = front.open({"prompt": "x" * 400, "stream": True})
    assert response.read1(100) == b"data: 1\n\n"  # the worker waits for this test to go on
    state = front.fleet.state()
    assert busy(front) == 1 and sum(worker["unread_tokens"] for worker in state) == 0
    (used,) = [worker for worker in workers if worker.seen]
    used.proceed.set()
    response.close()
    connection.close()
    assert used.gone.wait(10), "the worker never learned that the client had left"
    wait_for(lambda: busy(front) == 0)


def test_bad_requests_never_reach_a_worker(front, workers):
    connection = http.client.HTTPConnection(*front.server.server_address, timeout=20)
    connection.request("POST", "/v1/completions", "{")
    assert connection.getresponse().status == 400
    assert not any(worker.seen for worker in workers)


def test_health_and_models_through_the_router(front, workers):
    connection = http.client.HTTPConnection(*front.server.server_address, timeout=20)
    connection.request("GET", "/health")
    response = connection.getresponse()
    assert response.status == 200
    assert [w["address"] for w in json.loads(response.read())["workers"]] == [
        worker.address for worker in workers
    ]


def test_answers_of_real_workers_are_the_same_through_the_router():
    pytest.importorskip("tokenizers")
    import torch
    from test_server import VOCAB, byte_tokenizer, make_engine

    from flux.server import Formats, Serving, Text
    from flux.server import make_handler as make_server

    text, servers = Text(byte_tokenizer()), []
    for _ in range(2):
        serving = Serving(make_engine())
        formats = Formats(text, VOCAB, torch.device("cpu"))
        server = HttpServer(("127.0.0.1", 0), make_server(serving, text, formats, "tiny"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append((serving, server))
    direct = Front(["{}:{}".format(*servers[0][1].server_address)])
    front = Front(["{}:{}".format(*server.server_address) for _, server in servers])
    used = set()
    for i in range(6):
        body = {"prompt": [i, *range(40)], "max_tokens": 12, "seed": i, "temperature": 0.8}
        body |= {"ignore_eos": True}
        status, answer, worker = front.ask(body)
        assert status == 200
        expected = json.loads(direct.ask(body)[1])
        assert json.loads(answer)["choices"] == expected["choices"]
        assert json.loads(answer)["usage"]["completion_tokens"] == 12
        _, streamed, other = front.ask(body | {"stream": True})
        assert streamed.endswith("data: [DONE]\n\n")
        used |= {worker, other}
    assert len(used) == 2
    for serving, server in servers:
        server.shutdown()
        server.server_close()
        serving.close()
    front.stop()
    direct.stop()
