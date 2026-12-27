"""One model on several GPUs: each holds a share of every layer.

Attention heads and MLP channels are divided. The two matrices that write back into the hidden state
then see only a part of their input on each GPU, so their outputs have to be added up, twice per
layer (Megatron-LM, arXiv 1909.08053).

Launching a step already takes one CPU core most of the step, so every GPU gets a process of its
own. The first one runs the engine and picks the tokens. The others only learn the `Layout` of each
step and compute their share. If one process ends, all of them do.
"""

from __future__ import annotations

import atexit
import os
import pickle
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from multiprocessing import connection, get_context, parent_process
from pathlib import Path

import torch
import torch.distributed as dist

from .model import Model
from .worker import Layout, Worker


def stop() -> None:
    """A process that waits for a sum with a dead one cannot be woken, only ended."""
    print("flux: another GPU's process ended", file=sys.stderr, flush=True)
    os._exit(1)


def join(folder: str, device: str, rank: int, gpus: int) -> None:
    if device == "cuda":
        torch.cuda.set_device(rank)  # so "cuda" means this process's own GPU from here on
    backend = {"cuda": "nccl", "cpu": "gloo"}[device]
    store = dist.FileStore(f"{folder}/store", gpus)
    dist.init_process_group(backend, store=store, rank=rank, world_size=gpus)


def follow(
    steps: connection.Connection, folder: str, path: Path, rank: int, gpus: int, load: tuple
) -> None:
    threading.Thread(target=lambda: (parent_process().join(), stop()), daemon=True).start()
    torch.set_num_threads(max(1, torch.get_num_threads() // gpus))
    join(folder, load[0], rank, gpus)
    model = Model.load(path, *load, rank=rank, gpus=gpus)
    steps.send("loaded")
    worker = Worker(model, *steps.recv())
    while True:
        layout = pickle.loads(steps.recv_bytes())
        worker.copy(layout.saves, layout.loads)
        worker.run(layout)


class Followers:
    """The other GPUs, as seen by the first one."""

    def __init__(self, steps: list[connection.Connection], processes: list) -> None:
        self.steps, self.processes = steps, processes
        self.closing = False

    def watch(self, lost: Callable[[], None]) -> None:
        connection.wait([p.sentinel for p in self.processes])
        if not self.closing:
            lost()

    def start(self, *memory: object) -> None:
        for steps in self.steps:
            steps.send(memory)

    def send(self, layout: Layout) -> None:
        message = pickle.dumps(layout, pickle.HIGHEST_PROTOCOL)
        for steps in self.steps:
            steps.send_bytes(message)

    def close(self) -> None:
        self.closing = True
        for process in self.processes:
            process.kill()
            process.join()
        dist.destroy_process_group()


def load(
    path: Path,
    device: str,
    dtype: torch.dtype,
    gpus: int,
    bits: int = 16,
    lost: Callable[[], None] = stop,
) -> tuple[Model, Followers]:
    """This process's share of the model, and the processes with the others."""
    if device not in ("cuda", "cpu"):
        raise ValueError(f"a model can be split over NVIDIA GPUs, not over {device}")
    if device == "cuda" and torch.cuda.device_count() < gpus:
        raise ValueError(f"{gpus} GPUs asked for, but there are {torch.cuda.device_count()}")
    folder = tempfile.mkdtemp(prefix="flux_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    context, here, processes = get_context("spawn"), [], []
    for rank in range(1, gpus):
        ours, theirs = context.Pipe()
        process = context.Process(
            target=follow,
            args=(theirs, folder, path, rank, gpus, (device, dtype, bits)),
            daemon=True,
        )
        process.start()
        theirs.close()
        here.append(ours)
        processes.append(process)
    followers = Followers(here, processes)
    threading.Thread(target=followers.watch, args=(lost,), daemon=True).start()
    join(folder, device, 0, gpus)
    model = Model.load(path, device, dtype, bits, rank=0, gpus=gpus)
    for steps in here:
        steps.recv()
    return model, followers
