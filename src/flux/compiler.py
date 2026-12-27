"""Compiles schemas in a process of its own.

Python runs one thread at a time. While a schema compiles in the server's process, which can take
seconds, the thread that launches the model's steps hardly gets a turn, and all answers stop.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

from .grammar import Grammar
from .tools import calls_grammar


def compile_now(kind: str, wanted: object) -> Grammar:
    kinds = {"tools": calls_grammar, "choice": Grammar.of_texts, "schema": Grammar}
    return kinds[kind](wanted)


class Compiler:
    """The server's side. Requests are compiled one after the other.

    The process reads them from a pipe, so it ends when the server does, whatever the reason.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.start()

    def start(self) -> None:
        source = str(Path(__file__).parent.parent)
        path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
        self.process = subprocess.Popen(
            [sys.executable, "-m", "flux.compiler"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=os.environ | {"PYTHONPATH": path},
        )

    def __call__(self, kind: str, wanted: object) -> Grammar:
        """Raises what the compiler raised, or RuntimeError if its process died."""
        request = json.dumps([kind, wanted]).encode() + b"\n"
        with self.lock:
            try:
                self.process.stdin.write(request)
                self.process.stdin.flush()
                result = pickle.load(self.process.stdout)  # noqa: S301 (written by our own process)
            except (OSError, EOFError, pickle.UnpicklingError) as error:
                self.close()
                self.start()
                raise RuntimeError("the process that compiles schemas died") from error
        if isinstance(result, Exception):
            raise result
        return result

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        with contextlib.suppress(OSError):  # it sends what is left to a process that is gone
            self.process.stdin.close()
        self.process.stdout.close()


def main() -> None:
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    sys.stdout = sys.stderr  # nothing else may get into the answers
    for line in sys.stdin.buffer:
        try:
            result: object = compile_now(*json.loads(line))
        except Exception as error:
            result = error.with_traceback(None)
            result.__cause__ = result.__context__ = None
        pickle.dump(result, answers, protocol=pickle.HIGHEST_PROTOCOL)
        answers.flush()


if __name__ == "__main__":
    main()
