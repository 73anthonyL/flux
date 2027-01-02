"""Routing between several workers: the choice itself, in simulation, and over HTTP."""

import asyncio
import contextlib
import errno
import http.client
import json
import socket
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_model import TINY

from flux.cluster import simulate
from flux.cost_model import CostModel, Hardware
from flux.engine import Engine
from flux.executor import SimExecutor
from flux.kv_cache import KVCache
from flux.limits import Limits
from flux.router import SILENT, TRIES, Fleet, Gateway, prompt_keys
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
        self.mood, self.healthy, self.name = "fine", True, "w"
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
                    case "slow":
                        worker.proceed.wait(20)
                    case "large":
                        self.reply(200, {"text": "x" * 20_000_000})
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
                    case mood if mood in ("writes", "freezes") or mood.startswith("dies"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        body = worker.seen[-1]
                        tokens = [*body["answer_so_far"]]  # each is a word, but the first has none
                        tokens += range(len(tokens), 5)
                        lines = [f": {tokens[:1]}\ndata: hello\n\n"]
                        lines += [f": {[t]}\ndata: {worker.name}{t}\n\n" for t in tokens[1:]]
                        lines += ["data: [DONE]\n\n"]
                        if "no tokens" in worker.mood:
                            lines[1:] = [line.split("\n", 1)[1] for line in lines[1:]]
                        count = {
                            "writes": 6,
                            "dies at the end": 5,
                            "dies early": 1,
                            "dies first": 0,
                        }
                        self.wfile.write("".join(lines[: count.get(worker.mood, 3)]).encode())
                        if worker.mood == "freezes":
                            worker.proceed.wait(20)
                        elif worker.mood != "writes":
                            self.wfile.write(b": [77]\ndata: 7")  # it dies here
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

    def __init__(self, addresses: list[str], gateway=Gateway, **options) -> None:
        self.fleet = Fleet(addresses, **{"routing": Routing.LEAST_WORK, **options})
        self.loop, self.gateway = asyncio.new_event_loop(), gateway(self.fleet, patience=5)
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.server = self.do(self.gateway.listen("127.0.0.1", 0))
        self.address = self.server.sockets[0].getsockname()

    def do(self, work):
        return asyncio.run_coroutine_threadsafe(work, self.loop).result(20)

    def open(self, body: dict, path: str = "/v1/completions", method: str = "POST"):
        connection = http.client.HTTPConnection(*self.address, timeout=20)
        connection.request(method, path, json.dumps(body))
        return connection, connection.getresponse()

    def ask(self, *what) -> tuple[int, str, str | None]:
        _, response = self.open(*what)
        return response.status, response.read().decode(), response.headers["X-Flux-Worker"]

    def stop(self) -> None:
        async def end() -> None:
            self.server.close()
            for task in self.gateway.open:
                task.cancel()
            await asyncio.gather(*self.gateway.open, return_exceptions=True)

        self.do(end())
        self.loop.call_soon_threadsafe(self.loop.stop)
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
    for prompt in ("word" * 128, [5] * 130):  # versions of a model share no cached prompts
        a, b = (prompt_keys({"prompt": prompt, "model": name}, 64)[0] for name in ("poet", "judge"))
        assert len(a) == 2 and not set(a) & set(b)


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


def test_numbers_that_cannot_be_tokens_are_left_to_the_workers(front, workers):
    for tokens in ([2**70] * 200, [-1] * 200):
        assert front.ask({"prompt": tokens})[0] == 200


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
    assert "\n: " not in text and text[0] != ":"  # what the workers report is not for the client
    return [line.removeprefix("data: ") for line in text.split("\n\n") if line]


def test_another_worker_goes_on_with_a_stream(front, workers):
    workers[0].mood, workers[1].mood, workers[2].mood = "dies", "writes", "writes"
    workers[0].name = "a"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "a1", "a2", "w3", "w4", "[DONE]"]
    (first,), (second,) = [worker.seen for worker in workers if worker.seen]
    # Token 77 was reported, but nothing that the client has comes from it.
    assert (first.pop("answer_so_far"), second.pop("answer_so_far")) == ([], [0, 1, 2])
    assert first == second
    wait_for(lambda: busy(front) == 0)


def test_only_the_end_may_be_missing(front, workers):
    workers[0].mood, workers[1].mood, workers[2].mood = "dies at the end", "writes", "writes"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "w1", "w2", "w3", "w4", "[DONE]"]


def test_nothing_is_sent_before_the_first_event(front, workers):
    workers[0].mood, workers[1].mood, workers[2].mood = "dies first", "writes", "writes"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "w1", "w2", "w3", "w4", "[DONE]"]
    for worker in workers:
        worker.mood = "dies first"
    front.fleet.check()
    assert front.ask({"prompt": "x", "stream": True})[0] == 503


def test_a_stream_ends_if_nobody_knows_its_tokens(front, workers):
    for worker in workers:
        worker.mood = "dies, no tokens"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "w1", "w2"]  # without [DONE], so it is not whole
    assert sum(len(worker.seen) for worker in workers) == 1


def test_half_an_answer_waits_for_a_worker_to_come_back(front, workers, monkeypatch):
    workers[0].mood, workers[0].name = "dies", "a"
    workers[1].healthy = workers[2].healthy = False
    front.fleet.check()
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(front.ask, {"prompt": "x", "stream": True})
        wait_for(lambda: workers[0].seen and busy(front) == 0)
        time.sleep(0.3)
        assert not job.done()
        workers[1].healthy, workers[1].mood, workers[0].healthy = True, "writes", False
        front.fleet.check()
        assert words_of(job.result(10)[1]) == ["hello", "a1", "a2", "w3", "w4", "[DONE]"]

        # But not forever, and whoever has nothing yet is told at once.
        monkeypatch.setattr(Gateway, "WAIT", 0.3)
        workers[1].mood = "dies"
        assert words_of(front.ask({"prompt": "x", "stream": True})[1]) == ["hello", "w1", "w2"]
        began = time.time()
        assert front.ask({"prompt": "x", "stream": True})[0] == 503 and time.time() - began < 0.3


@pytest.mark.parametrize("second", ["dies", "dies early"])
def test_streams_are_not_taken_over_forever(front, workers, second):
    workers[0].mood, workers[1].mood, workers[2].mood = "dies", second, second
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "w1", "w2"]
    assert sum(len(worker.seen) for worker in workers) == TRIES


def test_a_worker_that_dies_while_catching_up_loses_nothing(front, workers, monkeypatch):
    monkeypatch.setattr("flux.router.TRIES", 3)
    workers[0].mood, workers[1].mood, workers[2].mood = "dies", "dies early", "writes"
    _, text, _ = front.ask({"prompt": "x", "stream": True})
    assert words_of(text) == ["hello", "w1", "w2", "w3", "w4", "[DONE]"]
    assert [w.seen[0]["answer_so_far"] for w in workers] == [[], [0, 1, 2], [0, 1, 2]]


def test_a_request_is_passed_on_as_it_is(front, workers):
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


def test_what_a_frozen_worker_has_goes_to_another(front, workers):
    workers[0].mood, workers[0].name = "freezes", "a"
    workers[1].mood = workers[2].mood = "writes"
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(front.ask, {"prompt": "x", "stream": True})
        wait_for(lambda: workers[0].seen)
        for _ in range(SILENT - 1):
            front.fleet.heard(0, None)
        assert [w["up"] for w in front.fleet.state()] == [False, True, True]
        time.sleep(0.1)
        assert not job.done()  # it may only be busy
        front.fleet.heard(0, None)
        assert words_of(job.result(10)[1]) == ["hello", "a1", "a2", "w3", "w4", "[DONE]"]
    workers[0].proceed.set()
    front.fleet.heard(0, True)
    assert front.fleet.missed[0] == 0 and front.fleet.state()[0]["up"]
    wait_for(lambda: busy(front) == 0)


def test_whoever_would_wait_too_long_is_turned_away(front, workers):
    front.fleet.router.most_each = 1
    for worker in workers:
        worker.mood = "streams"
    opened = [front.open({"prompt": f"{i}" * 400, "stream": True}) for i in range(3)]
    assert [w["unfinished"] for w in front.fleet.state()] == [1, 1, 1]
    connection, response = front.open({"prompt": "0" * 400})  # although one of them has it cached
    assert response.status == 429 and response.headers["Retry-After"] == "1"
    assert "busy" in json.loads(response.read())["error"]["message"]
    assert "flux_router_turned_away_total 1" in front.ask({}, "/metrics", "GET")[1]
    workers[1].mood = "fine"
    workers[1].proceed.set()
    assert opened[1][1].read().startswith(b"data: 1")
    wait_for(lambda: [w["unfinished"] for w in front.fleet.state()] == [1, 0, 1])
    front.fleet.heard(1, True)  # its answer had no end, so it counted as down
    assert front.ask({"prompt": "0" * 400})[2] == workers[1].address  # the only one with room
    for worker in workers:
        worker.healthy = False
    front.fleet.check()
    assert front.ask({"prompt": "x"})[0] == 503  # nobody is there, which is not the same


def test_an_answer_that_has_begun_is_never_turned_away(front, workers):
    front.fleet.router.most_each = 1
    workers[0].mood, workers[0].name = "freezes", "a"
    workers[1].mood = workers[2].mood = "streams"
    begun = front.open({"prompt": "x", "stream": True})[1]
    others = [front.open({"prompt": "y" * 400, "stream": True}) for _ in range(2)]
    assert [w["unfinished"] for w in front.fleet.state()] == [1, 1, 1]
    workers[1].mood = workers[2].mood = "writes"
    for _ in range(SILENT):
        front.fleet.heard(0, None)
    assert words_of(begun.read().decode()) == ["hello", "a1", "a2", "w3", "w4", "[DONE]"]
    assert len(others) == 2 and front.fleet.turned_away == 0
    workers[0].proceed.set()


def test_bad_requests_never_reach_a_worker(front, workers):
    connection = http.client.HTTPConnection(*front.address, timeout=20)
    connection.request("POST", "/v1/completions", "{")
    assert connection.getresponse().status == 400
    assert not any(worker.seen for worker in workers)


def test_a_worker_stops_for_a_client_that_left_before_the_answer_began(front, workers):
    front.gateway.patience = 1000
    workers[0].mood = "slow"
    connection = http.client.HTTPConnection(*front.address, timeout=20)
    connection.request("POST", "/v1/completions", json.dumps({"prompt": "0" * 400}))
    wait_for(lambda: front.fleet.state()[0]["unfinished"] == 1)
    connection.close()
    wait_for(lambda: front.fleet.state()[0]["unfinished"] == 0)
    assert not front.gateway.to_workers[0] and front.fleet.failed == [0, 0, 0]
    workers[0].proceed.set()


def test_a_client_that_does_not_read_is_given_up(front, workers):
    front.gateway.patience = 0.5
    workers[0].mood = "large"
    connection = socket.socket()
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    connection.connect(front.address)
    connection.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 15\r\n\r\n")
    connection.sendall(b'{"prompt": "0"}')
    wait_for(lambda: workers[0].seen)
    wait_for(lambda: not front.gateway.open)
    got = 0  # what was already on its way, and not the rest, which the router no longer keeps
    with contextlib.suppress(ConnectionResetError):
        while data := connection.recv(2**20):
            got += len(data)
    assert got < 20_000_000
    connection.close()


def test_running_out_of_files_is_not_the_fault_of_the_workers(front, workers, monkeypatch):
    def full(*_: object, **__: object) -> None:
        raise OSError(errno.EMFILE, "too many open files")

    with monkeypatch.context() as patch:
        patch.setattr(http.client.HTTPConnection, "connect", full)
        for _ in range(SILENT):
            front.fleet.check()
    monkeypatch.setattr(asyncio, "open_connection", full)
    status, _ = front.do(raw_request(front.address, b'{"prompt": "0"}'))
    assert status == 503 and front.fleet.failed == [0, 0, 0]
    assert all(worker["up"] for worker in front.fleet.state())


def test_too_many_connections_are_refused(front, workers):
    front.gateway.most_open = 2
    idle = [socket.create_connection(front.address) for _ in range(2)]
    wait_for(lambda: len(front.gateway.open) == 2)
    assert front.ask({"prompt": "0"})[0] == 503
    for connection in idle:
        connection.close()
    wait_for(lambda: not front.gateway.open)
    assert front.ask({"prompt": "0"})[0] == 200


def test_a_refused_client_that_is_still_sending_learns_why(front, workers):
    front.gateway.most_open = 0
    with socket.create_connection(front.address) as slow:
        for part in (b"POST /v1/completions HTTP/1.1\r\n", b"Content-Length: 2\r\n\r\n", b"{}"):
            time.sleep(0.05)  # so that the router has refused it long before
            slow.sendall(part)
        assert slow.recv(65_536).startswith(b"HTTP/1.1 503 ")
    wait_for(lambda: not front.gateway.open)


async def raw_request(address: tuple[str, int], body: bytes) -> tuple[int, bytes]:
    """Without `asyncio.open_connection`, which a test may have replaced."""
    loop = asyncio.get_running_loop()
    with socket.socket() as connection:
        connection.setblocking(False)
        await loop.sock_connect(connection, address)
        head = b"POST /v1/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body)
        await loop.sock_sendall(connection, head + body)
        reply = b""
        while data := await loop.sock_recv(connection, 65_536):
            reply += data
    return int(reply.split()[1]), reply.partition(b"\r\n\r\n")[2]


@pytest.mark.parametrize(
    "body",
    [b" " * (9 * 2**20), b"[" * 200_000, '{"prompt": "0"}'.encode("utf-16")],
    ids=["too long", "too deep", "not UTF-8"],
)
def test_bodies_nobody_can_use_get_an_answer(front, workers, body):
    status, reply = front.do(raw_request(front.address, body))
    assert status == 400 and b"body" in reply
    assert not any(worker.seen for worker in workers)


def test_a_long_prompt_is_passed_on_without_growing(front, workers):
    workers[0].mood = "writes"
    prompt = "\u4f60" * 2_000_000  # three bytes each, and six if they are escaped
    body = json.dumps({"prompt": prompt, "stream": True}, ensure_ascii=False).encode()
    status, reply = front.do(raw_request(front.address, body))
    assert status == 200 and reply.endswith(b"[DONE]\n\n")
    assert workers[0].seen == [{"prompt": prompt, "stream": True, "answer_so_far": []}]


def test_a_client_without_a_key_or_with_too_many_requests_is_refused(front, workers):
    front.gateway.limits = Limits({"secret": "ann"}, per_minute=1, burst=2, most_tokens=9)

    def ask(key: str, **body: object) -> http.client.HTTPResponse:
        connection = http.client.HTTPConnection(*front.address, timeout=20)
        headers = {"Authorization": f"Bearer {key}"}
        connection.request("POST", "/v1/completions", json.dumps({"prompt": "0"} | body), headers)
        return connection.getresponse()

    refused = ask("wrong")
    assert refused.status == 401 and refused.headers["WWW-Authenticate"] == "Bearer"
    assert not any(worker.seen for worker in workers)
    assert ask("secret").status == 200 and ask("secret", max_tokens=10).status == 400
    assert [body for worker in workers for body in worker.seen] == [
        {"prompt": "0", "max_tokens": 9}
    ]
    late = ask("secret")
    assert late.status == 429 and 55 <= int(late.headers["Retry-After"]) <= 60
    assert front.ask({}, "/health", "GET")[0] == 200  # for whoever checks the router


def test_a_router_can_stand_behind_another_one(front, workers):
    """Which passes on what the client already has, if this one takes over from another."""
    workers[0].mood = "writes"
    front.ask({"prompt": "0", "stream": True, "answer_so_far": [0, 1, 2]})
    assert workers[0].seen[-1]["answer_so_far"] == [0, 1, 2]


def test_a_worker_may_have_an_address_of_the_newer_kind():
    class Server(HttpServer):
        address_family = socket.AF_INET6

    class Handler(JsonHandler):
        def do_GET(self) -> None:
            self.reply(200, {})

        def do_POST(self) -> None:
            self.reply(200, {"got": self.parse(self.read_raw())})

    server = Server(("::1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    front = Front([f"[::1]:{server.server_address[1]}"], check_every=1000)
    try:
        assert front.ask({"prompt": "0"})[:2] == (200, '{"got": {"prompt": "0"}}')
    finally:
        front.stop()
        server.shutdown()
        server.server_close()


def test_health_and_models_through_the_router(front, workers):
    connection = http.client.HTTPConnection(*front.address, timeout=20)
    connection.request("GET", "/health")
    response = connection.getresponse()
    assert response.status == 200
    assert [w["address"] for w in json.loads(response.read())["workers"]] == [
        worker.address for worker in workers
    ]


def test_answers_of_real_workers_are_the_same_through_the_router():
    pytest.importorskip("tokenizers")
    import torch
    from test_server import VOCAB, byte_text, make_engine

    from flux.server import Formats, Serving
    from flux.server import make_handler as make_server

    text, servers = byte_text(), []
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


SCHEMA = {"type": "object", "properties": {"n": {"type": "string", "maxLength": 9}}}
KINDS = {
    "text": ("/v1/completions", {"prompt": [5, *range(30)]}),
    "schema": (
        "/v1/completions",
        {
            "prompt": [6, *range(30)],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": SCHEMA | {"required": ["n"]}},
            },
        },
    ),
    "calls": (
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": SCHEMA}}],
            "tool_choice": "required",
        },
    ),
}


@pytest.mark.parametrize("steps", [1, 2, 7, 20])
@pytest.mark.parametrize("kind", KINDS)
def test_a_different_model_can_finish_an_answer(kind, steps):
    """The second worker has other weights and would never write the same beginning. So this only
    works if it really goes on from the tokens of the first."""
    pytest.importorskip("tokenizers")
    import torch
    from test_server import VOCAB, byte_text, make_engine

    from flux.server import Formats, Serving
    from flux.server import make_handler as make_server

    text, servers, requests = byte_text(), [], []
    for i in range(2):
        engine = make_engine()
        engine.executor.model.embed[:] = engine.executor.model.embed.roll(i, dims=0)
        serving = Serving(engine)
        formats = Formats(text, VOCAB, torch.device("cpu"))
        server = HttpServer(("127.0.0.1", 0), make_server(serving, text, formats, "tiny"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append((serving, server))
        add = engine.scheduler.add
        engine.scheduler.add = lambda request, add=add: requests.append(request) or add(request)
    front = Front(["{}:{}".format(*server.server_address) for _, server in servers])

    first, step, left = servers[0][0].engine, servers[0][0].engine.step, iter(range(steps))

    def step_or_fail():
        if next(left, None) is None:
            raise RuntimeError("out of order")
        return step()

    first.step = step_or_fail
    path, body = KINDS[kind]
    settings = {"max_tokens": 48, "seed": 3, "temperature": 1.0, "stream": True}
    _, response = front.open(body | settings, path)
    events = [line[6:] for line in response.read().decode().split("\n\n") if line]
    assert events.pop() == "[DONE]"
    choices = [json.loads(event)["choices"][0] for event in events]

    broken, whole = requests
    assert not whole.closed or whole.output  # it ran
    given = len(whole.begun)
    assert whole.output[:given] == broken.output[:given] and len(whole.output) > given
    assert given <= len(broken.output)
    if kind == "text":
        assert given >= steps - 3  # all but a few that only made half a character
        got = "".join(choice["text"] for choice in choices)
        assert got == "".join(text.pieces(whole.output))
    elif kind == "schema":
        assert len(json.loads("".join(choice["text"] for choice in choices))["n"]) <= 9
    else:
        calls = [c["delta"]["tool_calls"][0] for c in choices if "tool_calls" in c["delta"]]
        assert calls and all(set(json.loads(c["function"]["arguments"])) <= {"n"} for c in calls)
    assert choices[-1]["finish_reason"] in ("stop", "length", "tool_calls")
    assert front.fleet.failed == [1, 0]
    for serving, server in servers:
        server.shutdown()
        server.server_close()
        serving.close()
    front.stop()
