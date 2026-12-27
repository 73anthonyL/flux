"""Breaks the containers of compose.yaml one after the other, each in the middle of an answer.

    docker compose up --build --wait
    python bench/containers.py --out containers.json

The other tests kill processes on one machine, where the system closes the connections of the dead.
Containers have a network of their own. If a cable is pulled there, nobody hears anything any more.

Every answer has to be the one that was written before without any trouble. Killing a container from
outside needs root, because Docker does not restart one that `docker kill` has ended.
"""

from __future__ import annotations

import argparse
import http.client
import json
import subprocess
import time
import urllib.parse
from collections.abc import Callable, Iterator
from pathlib import Path

ROUTER, PROMETHEUS = "127.0.0.1:8000", "127.0.0.1:9090"
PROJECT, NETWORK = "flux", "flux_default"
QUESTION = {
    "messages": [{"role": "user", "content": "Write a long story about a lighthouse."}],
    "stream": True,
    "seed": 7,
    "temperature": 0.7,
    "ignore_eos": True,
}


def docker(*command: str, root: bool = False) -> str:
    whole = [*(["sudo"] if root else []), *command]
    return subprocess.run(whole, check=True, capture_output=True, text=True).stdout.strip()


def container(service: str) -> str:
    return f"{PROJECT}-{service}-1"


def crash(service: str) -> None:
    pid = docker("docker", "inspect", "--format", "{{.State.Pid}}", container(service))
    docker("kill", "-9", pid, root=True)


def freeze(service: str) -> None:
    docker("docker", "pause", container(service))


def thaw(service: str) -> None:
    docker("docker", "unpause", container(service))


def unplug(service: str) -> None:
    docker("docker", "network", "disconnect", NETWORK, container(service))


def plug_in(service: str) -> None:
    docker("docker", "network", "connect", "--alias", service, NETWORK, container(service))


def restart(service: str) -> subprocess.Popen:
    """Ends once the container has started again, which it only does after its last answer."""
    return subprocess.Popen(["docker", "compose", "restart", service], stderr=subprocess.DEVNULL)


def nothing(service: str) -> None:
    pass


ACCIDENTS: dict[str, tuple[Callable[[str], subprocess.Popen | None], Callable[[str], None]]] = {
    "crash": (crash, nothing),  # Docker starts it again
    "freeze": (freeze, thaw),
    "unplug": (unplug, plug_in),
    "restart": (restart, nothing),
}


def get(address: str, path: str) -> dict:
    connection = http.client.HTTPConnection(address, timeout=10)
    try:
        connection.request("GET", path)
        return json.loads(connection.getresponse().read())
    finally:
        connection.close()


def wait_for(what: str, condition: Callable[[], bool], seconds: float = 180) -> float:
    start = time.monotonic()
    while not condition():
        if time.monotonic() - start > seconds:
            raise TimeoutError(f"{what} did not happen within {seconds:.0f} s")
        time.sleep(0.2)
    return time.monotonic() - start


def all_up() -> bool:
    return all(worker["up"] for worker in get(ROUTER, "/health")["workers"])


class Reply:
    """An answer while it is being written."""

    def __init__(self, tokens: int) -> None:
        connection = http.client.HTTPConnection(ROUTER, timeout=120)
        connection.request(
            "POST", "/v1/chat/completions", json.dumps(QUESTION | {"max_tokens": tokens})
        )
        self.response = connection.getresponse()
        if self.response.status != 200:
            raise RuntimeError(self.response.read().decode())
        self.server = self.response.headers["X-Flux-Worker"].split(":")[0]
        self.text, self.pauses, self.whole = "", [], False
        self.pieces = self.read()

    def read(self) -> Iterator[None]:
        before = time.monotonic()
        for line in self.response:
            if line == b"data: [DONE]\n":
                self.whole = True
            elif line.startswith(b"data: "):
                now = time.monotonic()
                self.pauses.append(now - before)
                before = now
                self.text += json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                yield

    def finish(self) -> None:
        for _ in self.pieces:
            pass


def try_out(name: str, tokens: int, expected: str) -> dict:
    cause, repair = ACCIDENTS[name]
    reply = Reply(tokens)
    for _ in range(tokens // 4):
        next(reply.pieces)
    begun = len(reply.pauses)
    under_way = cause(reply.server)
    reply.finish()
    repair(reply.server)
    if under_way:
        under_way.wait()
    return {
        "accident": name,
        "server": reply.server,
        "same_answer": reply.whole and reply.text == expected,
        "events_before": begun,
        "events": len(reply.pauses),
        "longest_pause_s": max(reply.pauses[begun:]),
        "usual_pause_s": sorted(reply.pauses)[len(reply.pauses) // 2],
        "back_after_s": wait_for(f"{reply.server} after {name}", all_up),
    }


def recorded(query: str) -> dict[str, float]:
    """What Prometheus knows, by the address it was read from."""
    path = "/api/v1/query?" + urllib.parse.urlencode({"query": query})
    found = get(PROMETHEUS, path)["data"]["result"]
    return {row["metric"].get("instance", ""): float(row["value"][1]) for row in found}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens", type=int, default=160, help="in every answer")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--accidents", nargs="+", choices=ACCIDENTS, default=[*ACCIDENTS])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    wait_for("both servers up", all_up)
    model = get(ROUTER, "/v1/models")["data"][0]["id"]
    calm = Reply(args.tokens)
    calm.finish()
    print(f"{model}: {calm.text[:200]!r}...")
    rows = []
    for name in args.accidents * args.rounds:
        rows.append(try_out(name, args.tokens, calm.text))
        print(json.dumps(rows[-1]), flush=True)

    wait_for("Prometheus reading all three", lambda: list(recorded("up").values()) == [1.0] * 3)
    written = recorded("flux_output_tokens_total")
    failures = sum(recorded("sum(flux_router_failures_total)").values())
    print(f"Prometheus: tokens {written}, failures {failures:.0f}")
    result = {"model": model, "tokens": args.tokens, "accidents": rows}
    result |= {"tokens_by_server": written, "failures": failures}
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    wrong = [row["accident"] for row in rows if not row["same_answer"]]
    if wrong or not calm.whole:
        raise SystemExit(f"not the same answer after: {', '.join(wrong) or 'no accident'}")


if __name__ == "__main__":
    main()
