"""Builds the CUDA kernels without an NVIDIA GPU: for the CPU, and to machine code for a T4."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def source(kernel: str) -> str:
    return str(HERE.parent / f"src/flux/{kernel}.cu")


def emulate(kernel: str, defines: list[str], library: Path) -> ctypes.CDLL:
    """The kernel as a library that runs on the CPU."""
    probe = library.with_suffix(".cpp")
    probe.write_text("float f(_Float16 x) { return x; }")
    for compiler in filter(None, map(shutil.which, ("clang++", "g++"))):
        command = [compiler, "-c", str(probe), "-o", str(library.with_suffix(".o"))]
        if subprocess.run(command, capture_output=True).returncode == 0:
            break
    else:
        pytest.skip("needs a C++ compiler with _Float16, such as g++ 13")
    flags = ["-std=c++17", "-O2", "-w", "-shared", "-fPIC", f'-DKERNEL_FILE="{source(kernel)}"']
    emulator = str(HERE / "cuda_emulator/emulate.cpp")
    subprocess.run([compiler, *flags, *defines, emulator, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


def find_clang() -> str | None:
    for path in ("/opt/homebrew/opt/llvm/bin/clang", shutil.which("clang")):
        if path and Path(path).exists():
            targets = subprocess.run([path, "--print-targets"], capture_output=True, text=True)
            if "nvptx64" in targets.stdout:
                return path
    return None


needs_clang = pytest.mark.skipif(
    find_clang() is None, reason="needs a clang that can target NVIDIA GPUs"
)


def machine_code(kernel: str, defines: list[str], out: Path) -> str:
    """The kernel in PTX for a T4."""
    flags = "-x cuda --cuda-device-only -nocudainc -nocudalib -fdeclspec -std=c++17 -O3 -S"
    target = ["--cuda-gpu-arch=sm_75", "--cuda-feature=+ptx65"]
    header = ["-include", str(HERE / "cuda_emulator/device_stub.h")]
    command = [find_clang(), *flags.split(), *target, *header, *defines, source(kernel)]
    subprocess.run([*command, "-o", str(out)], check=True)
    return out.read_text()
