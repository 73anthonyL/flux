"""Real servers behind the router, which die, freeze and restart while clients use every feature.

    python bench/soak.py --minutes 10 --out results/m1_soak.json

Clients send random mixes of what the API offers: whole and streamed answers, chats, schemas, lists
of texts, tool calls, adapters, long and repeated prompts. Some hang up early, and some send
nonsense. All the while a random server is killed, stopped in its tracks, or asked to restart, every
few seconds. With `--kill-router`, so is the router, but only killed.

Every answer is then compared with what a server says that nobody disturbs. The model is tiny and
random and runs in float64 on the CPU, where the same request always has the same answer.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
from common import environment
from test_adapters import write_adapter
from test_fleet import ask, free_port, start, wait_for, workers_of
from test_model import TINY, hf_model
from test_server import TIME, VOCAB, WEATHER, write_snapshot

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer", "maximum": 99}, "ok": {"type": "boolean"}},
    "required": ["n", "ok"],
}
NONSENSE = (
    b"not json",
    b'{"prompt": "\\ud800"}',
    b'{"prompt": "x", "response_format": "json_schema"}',
    b'{"prompt": [99999999999999999999999]}',
    b'{"prompt": "x", "max_tokens": 100000}',
    b'{"prompt": "x", "answer_so_far": [-1]}',
    b'{"prompt": "x", "model": "nobody"}',
    b'{"messages": [{"role": "assistant", "tool_calls": 5}]}',
    b"[]",
    b"5",
)


def random_request(rng: random.Random) -> tuple[str, dict]:
    """The path and the body. All of it has only one right answer, because it has a seed."""
    start_, more = rng.randrange(6), rng.choice([3, 20, 60, 150])
    prompt = [start_] * rng.choice([0, 16, 64]) + [rng.randrange(200) for _ in range(more)]
    body = {
        "seed": rng.randrange(1000),
        "temperature": rng.choice([0, 0.7, 1.3]),
        "top_p": rng.choice([1, 1, 0.8, 0]),
        "max_tokens": rng.choice([1, 5, 40, 120]),
        "stream": rng.random() < 0.6,
        "model": rng.choice(["base", "poet", "judge", "clerk"]),
        "stream_options": {"include_usage": True},
    }
    if rng.random() < 0.3:
        body["stop"] = rng.sample("abcdefghij0123456789", 2)
    kind = rng.choice(["text", "text", "chat", "schema", "choice", "tools"])
    if kind == "text":
        body |= {"prompt": prompt, "ignore_eos": rng.random() < 0.5}
        return "/v1/completions", body | {"logprobs": rng.choice([None, 0, 3])}
    if kind == "schema":
        wanted = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
        return "/v1/completions", body | {"prompt": prompt, "response_format": wanted}
    if kind == "choice":
        texts = {"choice": ["yes", "no", "maybe later"]}
        return "/v1/completions", body | {"prompt": prompt, "structured_outputs": texts}
    content = "".join(chr(97 + token % 26) for token in prompt)
    body["messages"] = [{"role": "user", "content": content}]
    if kind == "tools":
        body |= {"tools": [WEATHER, TIME], "tool_choice": rng.choice(["auto", "required"])}
    return "/v1/chat/completions", body


def answer_of(status: int, reply: str) -> object:
    """What the answer says, without its number, its time and the ids of its calls. Of the
    probabilities, which another batch may round in another way, only whether all are there."""
    if status != 200:
        return status
    if not reply.startswith("data: "):
        whole = json.loads(reply)
        choice, made = whole["choices"][0], whole["usage"]["completion_tokens"]
        likely = [choice.get("logprobs")]
        message = choice.get("message") or {"content": choice["text"]}
        text, calls, reason = message["content"], message.get("tool_calls"), choice["finish_reason"]
    else:
        events = [e.removeprefix("data: ") for e in reply.split("\n\n") if e]
        if events[-1] != "[DONE]":
            return "broken off"
        text, calls, reason, likely = "", [], None, []
        *events, last = map(json.loads, events[:-1])
        made = last["usage"]["completion_tokens"]
        for event in events:
            choice = event["choices"][0]
            delta = choice.get("delta") or {"content": choice.get("text")}
            text += delta.get("content") or ""
            calls += delta.get("tool_calls") or []
            reason = choice["finish_reason"] or reason
            likely.append(choice.get("logprobs"))
    functions = [(c["function"]["name"], c["function"]["arguments"]) for c in calls or []]
    described = [(t, p is not None) for x in likely if x for t, p in pairs(x)]
    return [(text or "").rstrip() if functions else text or "", functions, reason, made, described]


def pairs(logprobs: dict) -> zip:
    return zip(logprobs["tokens"], logprobs["token_logprobs"], strict=True)


def send(port: int, path: str, raw: bytes, hang_up_after: int | None) -> tuple[int, str] | None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        connection.request("POST", path, raw)
        response = connection.getresponse()
        if hang_up_after is not None:
            response.read(hang_up_after)
            return None
        return response.status, response.read().decode()
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--servers", type=int, default=3)
    parser.add_argument("--clients", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=float, default=3, help="seconds between two accidents")
    parser.add_argument(
        "--kill-router", type=float, metavar="SECONDS", help="about so often. It runs with --keep"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    folder = Path(tempfile.mkdtemp(prefix="flux_soak_"))
    config, base = replace(TINY, vocab_size=VOCAB), folder / "base"
    hf_model(config).save_pretrained(base)
    write_snapshot(base)
    # In float32 two tokens at the cut of top_p can be so close that rounding, which depends on the
    # batch, decides which of them may be drawn. That happened to 3 of 14,551 answers.
    options = ["--model", str(base), "--device", "cpu", "--dtype", "float64"]
    options += [
        "--kv-gb",
        "0.0012",
        "--main-memory-gb",
        "0.0012",
        "--adapters-at-once",
        "2",
        "--adapters",
    ]
    for seed, name in enumerate(("poet", "judge", "clerk")):
        write_adapter(folder / name, config, seed, 4, strength=0.4)
        options.append(f"{name}={folder / name}")
    ports, front, calm = [free_port() for _ in range(args.servers)], free_port(), free_port()
    drafts = ["--draft-tokens", "3"]
    processes = {
        port: start("flux.server", port, *options, *(drafts if i % 2 else []))
        for i, port in enumerate(ports)
    }
    processes[calm] = start("flux.server", calm, *options)
    addresses = [f"127.0.0.1:{port}" for port in ports]
    kept = ["--keep"] if args.kill_router else []
    processes[front] = start("flux.router", front, *kept, "--workers", *addresses)

    counts: Counter[str] = Counter()
    wrong: list[dict] = []
    sent: list[tuple[str, dict, object]] = []
    lock, stop = threading.Lock(), threading.Event()

    def client(number: int) -> None:
        rng = random.Random(f"{args.seed}:{number}")
        while not stop.is_set():
            if rng.random() < 0.1:
                raw, path = (
                    rng.choice(NONSENSE),
                    rng.choice(["/v1/completions", "/v1/chat/completions"]),
                )
                status, _ = send(front, path, raw, None)
                with lock:
                    counts["nonsense"] += 1
                    if status != 400:
                        wrong.append({"nonsense": raw.decode(), "status": status})
                continue
            path, body = random_request(rng)
            leaves = rng.choice([0, 1, 300]) if rng.random() < 0.1 else None
            result = send(front, path, json.dumps(body).encode(), leaves)
            with lock:
                if result is None:
                    counts["hung up"] += 1
                else:
                    counts["answered"] += 1
                    sent.append((path, body, answer_of(*result)))

    def failures() -> int:
        """Attempts that a server did not finish, as far as this router knows."""
        lines = ask(front, "/metrics")[1].splitlines()
        count = (line for line in lines if line.startswith("flux_router_failures_total"))
        return sum(int(line.split()[-1]) for line in count)

    def kill_routers() -> None:
        """Independently of the servers, so that both can die at the same time."""
        rng = random.Random(f"{args.seed}:router")
        while not stop.wait(rng.uniform(0.5, 1.5) * args.kill_router):
            before = failures()
            found = ["pgrep", "-P", str(processes[front].pid)]
            router = subprocess.run(found, capture_output=True, text=True).stdout.split()
            if router:  # or the last one is not replaced yet
                os.kill(int(router[0]), signal.SIGKILL)
                with lock:
                    counts["routers killed"] += 1
                    counts["failures"] += before

    def up() -> list[bool]:
        return [worker["up"] for worker in workers_of(front)]

    try:
        wait_for(lambda: up() == [True] * args.servers)
        wait_for(lambda: ask(calm, "/health")[0] == 200)
        began, rng = time.time(), random.Random(args.seed)
        threads = [threading.Thread(target=client, args=(i,)) for i in range(args.clients)]
        if args.kill_router:
            threads.append(threading.Thread(target=kill_routers))
        for thread in threads:
            thread.start()
        while time.time() < began + 60 * args.minutes:
            time.sleep(rng.uniform(0.5, 1.5) * args.every)
            i = rng.randrange(args.servers)
            if sum(up()) < 2 or not up()[i]:
                continue  # at least one has to survive
            how = rng.choices(["killed", "frozen", "restarted"], (6, 1, 2))[0]
            process = processes[ports[i]]
            if how == "frozen":  # it keeps its connections and says nothing more
                process.send_signal(signal.SIGSTOP)
                time.sleep(12)
                process.send_signal(signal.SIGKILL)
            else:
                process.send_signal(signal.SIGKILL if how == "killed" else signal.SIGTERM)
            process.wait()
            counts[f"servers {how}"] += 1
            processes[ports[i]] = start(
                "flux.server", ports[i], *options, *(drafts if i % 2 else [])
            )
            print(f"{time.time() - began:.0f} s", dict(counts), len(wrong), "wrong", flush=True)
        stop.set()
        for thread in threads:
            thread.join()
        seconds = time.time() - began
        failed = counts.pop("failures", 0) + failures()
        print("comparing with a server that nobody disturbs", flush=True)
        with ThreadPoolExecutor(16) as pool:
            again = pool.map(lambda x: answer_of(*ask(calm, x[0], x[1])), sent)
            for (path, body, answer), expected in zip(sent, again, strict=True):
                if answer != expected:
                    row = {"path": path, "body": body, "answer": answer, "expected": expected}
                    wrong.append(row)
    finally:
        stop.set()
        for process in processes.values():
            process.kill()
            process.wait()
    result = {
        "environment": environment("cpu"),
        "seconds": seconds,
        **counts,
        "attempts_that_a_server_failed": failed,
        "wrong": len(wrong),
        "examples": wrong[:20],
    }
    print(json.dumps(result, indent=1)[:4000])
    args.out.write_text(json.dumps(result, indent=1))
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
