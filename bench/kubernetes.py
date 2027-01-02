"""Upgrades, shrinks, grows and breaks flux on Kubernetes while clients read their answers.

    kind create cluster --config deploy/kubernetes/kind.yaml
    docker build -t flux-infer . && kind load docker-image flux-infer
    kubectl apply -f deploy/kubernetes/flux.yaml
    python bench/kubernetes.py --out kubernetes.json

Clients ask one question after the other and never try again: an answer that breaks off, a refused
connection or a single other word counts as lost. What each answer should be was written before,
while nothing else happened.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROUTER = "127.0.0.1:8000"
SUBJECTS = ("a lighthouse", "two snails", "a broken clock", "the last train", "a paper boat")
WAIT = "--timeout=600s"


def kubectl(*command: str) -> str:
    done = subprocess.run(["kubectl", *command], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"kubectl {' '.join(command)}: {done.stderr}")
    return done.stdout.strip()


@dataclass
class Reply:
    start: float
    end: float = 0.0
    text: str = ""
    servers: list[str] = field(default_factory=list)
    longest_pause: float = 0.0
    problem: str | None = None


def ask(subject: str, tokens: int) -> Reply:
    body = {
        "messages": [{"role": "user", "content": f"Write a long story about {subject}."}],
        "stream": True,
        "seed": 7,
        "temperature": 0.7,
        "ignore_eos": True,
        "max_tokens": tokens,
    }
    reply, whole = Reply(time.monotonic()), False
    connection = http.client.HTTPConnection(ROUTER, timeout=120)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body))
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"status {response.status}: {response.read(300)}")
        before = time.monotonic()
        for line in response:
            if line.startswith(b": worker "):
                reply.servers.append(line.decode().split()[2].split(".")[0])
            elif line == b"data: [DONE]\n":
                whole = True
            elif line.startswith(b"data: "):
                now = time.monotonic()
                reply.longest_pause = max(reply.longest_pause, now - before)
                before = now
                reply.text += json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
        if not whole:
            reply.problem = "broke off"
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, LookupError) as error:
        reply.problem = repr(error)
    finally:
        connection.close()
    reply.end = time.monotonic()
    return reply


class Clients:
    """Each asks the next question as soon as it has an answer."""

    def __init__(self, count: int, tokens: int, expected: dict[str, str]) -> None:
        self.tokens, self.expected = tokens, expected
        self.replies: list[Reply] = []
        self.stop = threading.Event()
        self.threads = [threading.Thread(target=self.read, args=(i,)) for i in range(count)]

    def read(self, i: int) -> None:
        while not self.stop.is_set():
            subject = SUBJECTS[i % len(SUBJECTS)]
            reply = ask(subject, self.tokens)
            if not reply.problem and reply.text != self.expected[subject]:
                reply.problem = f"another answer: {reply.text!r}"
            self.replies.append(reply)
            i += 1

    def __enter__(self) -> Clients:
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join()


def upgrade(kind: str) -> Callable[[], None]:
    """A new release, which replaces every pod. Here only the value of a variable is new."""

    def run() -> None:
        kubectl("set", "env", kind, f"RELEASE={time.time():.0f}")
        kubectl("rollout", "status", kind, WAIT)

    return run


def scale(replicas: int) -> Callable[[], None]:
    def run() -> None:
        kubectl("scale", "statefulset/server", f"--replicas={replicas}")
        kubectl("rollout", "status", "statefulset/server", WAIT)
        # That only waits for new ones. Those that leave still have answers to finish.
        for i in range(replicas, 6):
            kubectl("wait", "--for=delete", f"pod/server-{i}", WAIT)

    return run


def crash() -> None:
    """The process is killed at once, as if the machine had failed."""
    kubectl("delete", "pod", "server-0", "--grace-period=0", "--force")
    time.sleep(2)
    kubectl("rollout", "status", "statefulset/server", WAIT)


EVENTS: dict[str, Callable[[], None]] = {
    "nothing": lambda: time.sleep(20),
    "upgrade the servers": upgrade("statefulset/server"),
    "upgrade the routers": upgrade("deployment/router"),
    "from 3 servers to 1": scale(1),
    "from 1 server to 4": scale(4),
    "kill a server": crash,
}


def wait_until_served(seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError, http.client.HTTPException):
            connection = http.client.HTTPConnection(ROUTER, timeout=5)
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return
        time.sleep(1)
    raise TimeoutError("the router does not answer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=60, help="in every answer")
    parser.add_argument("--events", nargs="+", choices=EVENTS, default=[*EVENTS])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    wait_until_served()
    calm = {subject: ask(subject, args.tokens) for subject in SUBJECTS}
    if problems := [r.problem for r in calm.values() if r.problem]:
        raise SystemExit(f"wrong before anything happened: {problems}")
    expected = {subject: reply.text for subject, reply in calm.items()}

    rows, spans = [], []
    with Clients(args.clients, args.tokens, expected) as clients:
        time.sleep(5)
        for name in args.events:
            start = time.monotonic()
            EVENTS[name]()
            spans.append((name, start, time.monotonic()))
            print(f"{name}: {spans[-1][2] - start:.0f} s", flush=True)
            time.sleep(3)
    for name, start, end in spans:
        here = [r for r in clients.replies if r.start < end and r.end > start]
        rows.append(
            {
                "event": name,
                "seconds": round(end - start, 1),
                "answers": len(here),
                "open when it began": sum(r.start < start for r in here),
                "from more than one server": sum(len(set(r.servers)) > 1 for r in here),
                "lost": sum(r.problem is not None for r in here),
                "longest_pause_s": round(max(r.longest_pause for r in here), 2),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    lost = [r for r in clients.replies if r.problem]
    result = {
        "settings": {k: str(v) for k, v in vars(args).items()},
        "answers": len(clients.replies),
        "lost": len(lost),
        "events": rows,
        "problems": [asdict(r) for r in lost[:20]],
    }
    print(f"{len(clients.replies)} answers, {len(lost)} lost")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    if lost:
        raise SystemExit("\n".join(str(r.problem)[:300] for r in lost[:10]))


if __name__ == "__main__":
    main()
