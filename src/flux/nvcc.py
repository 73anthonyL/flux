"""Compiles a CUDA kernel the first time it is needed and loads it."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import Tensor

HERE = Path(__file__).parent


def build(name: str, defines: list[str], fast_math: bool = True) -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability()
    flags = ["-O3", *["-use_fast_math"] * fast_math, "-shared", "-Xcompiler", "-fPIC", "-std=c++17"]
    flags += [f"-arch=sm_{major}{minor}", *defines]
    source = HERE / f"{name}.cu"
    content = source.read_bytes() + (HERE / "kernels.cuh").read_bytes() + " ".join(flags).encode()
    version = hashlib.sha256(content).hexdigest()[:16]
    library = Path(tempfile.gettempdir()) / f"flux_{name}_{version}.so"
    if not library.exists():
        built = library.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(["nvcc", *flags, str(source), "-o", str(built)], check=True)
        built.rename(library)
    return ctypes.CDLL(str(library))


def pointer(tensor: Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())
