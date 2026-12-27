"""Uses the demo as its page does and writes down what happens, for visitors who come while the GPU
is switched off.

    python bench/record_demo.py --model DIR --out src/flux/demo_recording.json

It asks a question and kills the server that is writing the answer. Then it runs an edit with and
without guesses: the first of EDITS that the model gets right, whatever the times are. Nothing is
left out or made faster.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from common import environment

from flux.demo import free_ports
from flux.front import PAGE

QUESTION = "Tell me the story of a lighthouse keeper who finds a letter."
EDITS = [("variable", "seen", "latest"), ("variable", "period", "step")]
EDITS += [("variable", "guesses", "found"), ("parameter", "match", "length")]


def prompt_for(edit: tuple[str, str, str]) -> str:
    """The prompt of the page, which has the first of EDITS, with this one."""
    found = re.search(r"const EDIT = `(.*?[^\\])`;", PAGE.read_text(), re.DOTALL)
    sentence = "Rename the {} `{}` to `{}`."
    prompt = found[1].replace("\\`", "`")
    assert sentence.format(*EDITS[0]) in prompt
    return prompt.replace(sentence.format(*EDITS[0]), sentence.format(*edit))


def is_right(answer: str, prompt: str, edit: tuple[str, str, str]) -> bool:
    """Whether the function in the answer has the new name and does the same as before."""
    _, old, new = edit
    code = re.search(r"def .*?(?=\n```|\Z)", answer, re.DOTALL)
    if not code or re.search(rf"\b{old}\b", code[0]) or not re.search(rf"\b{new}\b", code[0]):
        return False
    numbers = random.Random(0)
    cases = [
        ([numbers.randrange(3) for _ in range(numbers.randrange(30))], numbers.randrange(1, 6))
        for _ in range(300)
    ]
    try:
        results = []
        for text in (code[0], prompt[prompt.index("def ") :]):
            space: dict = {}
            exec(text, space)
            results.append([space["repeats"](*case) for case in cases])
    except Exception:  # whatever a wrong function does
        return False
    return results[0] == results[1]


def text_of(run: dict) -> str:
    return "".join(what for _, kind, what in run["events"] if kind == "text")


def fetch(port: int, path: str, body: dict | None = None) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST" if body else "GET", path, json.dumps(body) if body else None)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: {response.status} {response.read()[:300]}")
        return json.loads(response.read())
    finally:
        connection.close()


def stream(port: int, options: dict, on: Callable[[str, str], None] = lambda *_: None) -> dict:
    """The events with their times in ms, as the page would have seen them."""
    body = {"stream": True, "stream_options": {"include_usage": True}} | options
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    began = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", json.dumps(body))
    response = connection.getresponse()
    events, tokens, done = [], 0, False
    if response.status != 200:
        raise RuntimeError(f"{response.status} {response.read()[:300]}")
    for raw in response:
        now, line = round(1e3 * (time.perf_counter() - began), 1), raw.decode().rstrip("\n")
        if line.startswith(": worker "):
            events.append([now, "worker", line[9:]])
            on(*events[-1][1:])
        elif line == "data: [DONE]":
            done = True
        elif line.startswith("data: "):
            chunk = json.loads(line[6:])
            if chunk["choices"] and (text := chunk["choices"][0]["delta"].get("content")):
                events.append([now, "text", text])
                on("text", text)
            tokens = (chunk.get("usage") or {}).get("completion_tokens", tokens)
    connection.close()
    if not done:
        raise RuntimeError("the answer broke off")
    return {"events": events, "tokens": tokens}


def ask(port: int, kill_after: int) -> dict:
    """The answer, and the state of the servers meanwhile."""
    states, over, began = [], threading.Event(), time.perf_counter()

    def look() -> None:
        while not over.wait(0.3):
            state = fetch(port, "/state")
            now = round(1e3 * (time.perf_counter() - began), 1)
            states.append([now, {"servers": state["servers"]}])

    first = fetch(port, "/state")
    states.append([0, {"servers": first["servers"]}])
    addresses = [server["address"] for server in first["servers"]]
    seen, writing = 0, 0

    def on(kind: str, what: str) -> None:
        nonlocal seen, writing
        if kind == "worker":
            writing = addresses.index(what)
        else:
            seen += 1
            if seen == kill_after:
                fetch(port, f"/kill/{writing}", {"x": 1})

    looker = threading.Thread(target=look)
    looker.start()
    try:
        options = {"max_tokens": 400, "temperature": 0.7, "seed": 1, "guess_ahead": False}
        answer = stream(port, options | {"messages": [{"role": "user", "content": QUESTION}]}, on)
    finally:
        over.set()
        looker.join()
    return {"prompt": QUESTION, "states": states} | answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", help="of the model, for the page")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kv-gb", default="1.5")
    parser.add_argument("--kill-after", type=int, default=90, help="pieces of text")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (port,) = free_ports(1)
    options = ["--model", args.model, "--device", args.device, "--kv-gb", args.kv_gb]
    options += ["--draft-tokens", "8", "--most-tokens", "400", "--port", str(port)]
    began = time.perf_counter()
    demo = subprocess.Popen([sys.executable, "-m", "flux.demo", "--servers", "2", *options])
    try:

        def wait_for_all() -> None:
            while True:
                if demo.poll() is not None:
                    raise SystemExit("the demo ended")
                try:
                    if all(s["up"] and s["now"] for s in fetch(port, "/state")["servers"]):
                        return
                except OSError:
                    pass
                time.sleep(0.2)

        wait_for_all()
        ready = time.perf_counter() - began
        for _ in range(2):  # the first answers are slower, once for each server
            stream(port, {"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 30})
        story = ask(port, args.kill_after)
        wait_for_all()
        for edit in EDITS:
            race: dict = {"prompt": prompt_for(edit)}
            question = {"messages": [{"role": "user", "content": race["prompt"]}]}
            question |= {"max_tokens": 400, "temperature": 0}
            for name in ("plain", "guessing"):
                race[name] = stream(port, question | {"guess_ahead": name == "guessing"})
            right = [
                is_right(text_of(race[n]), race["prompt"], edit) for n in ("plain", "guessing")
            ]
            print(edit, "right without and with guesses:", right, flush=True)
            if all(right):
                break
        else:
            print("NONE of the edits is right, the last one is in the recording")
        score = fetch(port, "/about")["score"]
    finally:
        demo.send_signal(signal.SIGTERM)
        demo.wait(60)
    where = environment(args.device)
    recording = {
        "made": time.strftime("%Y-%m-%d", time.gmtime()),
        "gpu": where["device_name"] if args.device == "cuda" else args.device,
        "model": args.name or args.model,
        "ready_s": round(ready, 1),
        "ask": story,
        "race": race,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(recording, separators=(",", ":")))
    print(f"ready after {ready:.1f} s, {args.out.stat().st_size / 1024:.0f} KiB, {score}")
    for name in ("plain", "guessing"):
        times = [at for at, kind, _ in race[name]["events"] if kind == "text"]
        speed = 1e3 * race[name]["tokens"] / (times[-1] - times[0])
        print(f"{name}: {race[name]['tokens']} tokens, {speed:.1f} per second")
    print("the same text:", text_of(race["plain"]) == text_of(race["guessing"]))
    print(text_of(race["guessing"]))


if __name__ == "__main__":
    main()
