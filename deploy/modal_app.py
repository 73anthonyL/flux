"""The demo on Modal: a page that is always there, and one T4 that runs while somebody uses it.

    pip install modal
    modal workspace proxy-tokens create --name flux-demo
    modal workspace proxy-tokens allow wk-... main                 # or it opens nothing
    modal secret create flux-demo-door KEY=wk-... SECRET=ws-...    # what the line above printed
    modal deploy deploy/modal_app.py

`page` needs no GPU and shows a recording and the score. Its button wakes `demo`, which only
answers to the token that `page` has, so nobody else can keep the GPU running. After HOURS per day
`page` lets nothing through. That is counted by the demo itself and is no guarantee, so set a
workspace budget in Modal's settings as well.
"""

import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8000
MOST_TOKENS = 400
HOURS = 1.5
"""At $0.54 for an hour of a T4, plus CPU and memory, a month of this stays below the $30 that
Modal's Starter plan gives away every month (December 2026)."""
SCORE = Path("/score")
SOURCE = Path(__file__).parent.parent / "src"


def prepare() -> None:
    """Runs while the image is built. A server that has started once has downloaded the model and
    compiled the kernels for this GPU, so that visitors do not wait for either."""
    command = [sys.executable, "-m", "flux.server", "--model", MODEL, "--port", str(PORT)]
    server = subprocess.Popen([*command, "--kv-gb", "0.5"])
    try:
        while server.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError(f"the server ended with code {server.returncode}")
    finally:
        server.terminate()
        server.wait()


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.2-devel-ubuntu24.04", add_python="3.13")
    .entrypoint([])  # the one of this image prints a page of text
    .pip_install("torch", "numpy", "safetensors", "huggingface_hub", "jinja2", "tokenizers<1")
    .run_commands("mkdir -p /models /kernels")
    .env({"PYTHONPATH": "/app/src", "HF_HOME": "/models", "TMPDIR": "/kernels"})
    .add_local_dir(SOURCE, "/app/src", copy=True, ignore=["**/__pycache__"])
    .run_function(prepare, gpu="T4", timeout=1800)
)
small = (
    modal.Image.debian_slim("3.13")
    .env({"PYTHONPATH": "/app/src"})
    .add_local_dir(SOURCE, "/app/src", ignore=["**/__pycache__"])
)
app = modal.App("flux-demo")
score = modal.Volume.from_name("flux-demo-score", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    min_containers=0,
    max_containers=1,  # or visitors would land on different demos
    scaledown_window=120,
    timeout=3600,
    volumes={str(SCORE): score},  # Modal saves it every few seconds, and when the container ends
)
@modal.concurrent(max_inputs=100)
@modal.web_server(PORT, startup_timeout=120, requires_proxy_auth=True)
def demo() -> None:
    options = ["--model", MODEL, "--servers", "2", "--kv-gb", "1.5", "--draft-tokens", "8"]
    limits = ["--most-each", "32", "--most-tokens", str(MOST_TOKENS), "--hours", str(HOURS)]
    address = ["--host", "0.0.0.0", "--port", str(PORT), "--score", str(SCORE)]
    alone = os.environ | {"HF_HUB_OFFLINE": "1"}  # the model is in the image
    subprocess.Popen([sys.executable, "-m", "flux.demo", *options, *limits, *address], env=alone)


@app.function(
    image=small,
    volumes={str(SCORE): score},
    secrets=[modal.Secret.from_name("flux-demo-door", required_keys=["KEY", "SECRET"])],
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(PORT, label="flux")
def page() -> None:
    import asyncio

    from flux.front import Front
    from flux.limits import Limits

    # Modal removes this header if a visitor sent it, and puts in the address that it saw.
    limits = Limits(
        per_minute=20, burst=20, most_tokens=MOST_TOKENS, client_header="X-Forwarded-For"
    )
    secret = {"Modal-Key": os.environ["KEY"], "Modal-Secret": os.environ["SECRET"]}
    front = Front(SCORE, demo.get_web_url(), HOURS, secret, score.reload, limits=limits)
    threading.Thread(target=asyncio.run, args=(front.stay("0.0.0.0", PORT),), daemon=True).start()
