"""The demo page on Modal, on one T4 that only runs while somebody uses the page.

    pip install modal
    modal deploy deploy/modal_app.py

What it can cost at most is one T4 around the clock, because there is never a second container.
Set a spending limit in Modal's settings all the same.
"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8000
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
app = modal.App("flux-demo", image=image)


@app.function(
    gpu="T4",
    min_containers=0,
    max_containers=1,  # or visitors would land on different demos
    scaledown_window=120,
    timeout=3600,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(PORT, startup_timeout=120)
def demo() -> None:
    options = ["--model", MODEL, "--servers", "2", "--kv-gb", "1.5"]
    limits = ["--most-each", "32", "--most-tokens", "400"]
    address = ["--host", "0.0.0.0", "--port", str(PORT)]
    alone = os.environ | {"HF_HUB_OFFLINE": "1"}  # the model is in the image
    subprocess.Popen([sys.executable, "-m", "flux.demo", *options, *limits, *address], env=alone)
