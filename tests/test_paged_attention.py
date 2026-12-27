"""Every attention kernel against the portable version, on histories of awkward lengths."""

import ctypes
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from flux.config import QWEN2_5_1_5B
from flux.paged_attention import CudaAttention, GatherAttention, MetalAttention, kernel_defines

HERE = Path(__file__).parent
BLOCK = 16
SMALL = replace(QWEN2_5_1_5B, hidden_size=256, num_heads=8, num_kv_heads=4)  # 2 queries, 32 wide
SHAPES = {"qwen2.5-1.5b": QWEN2_5_1_5B, "small": SMALL}

needs_metal = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")


def case(config, lengths: list[int], device: str, spread: float = 1.0):
    g = torch.Generator().manual_seed(sum(lengths))
    num_blocks, width = 160, -(-max(lengths) // BLOCK)

    def pool():
        shape = (num_blocks * BLOCK, config.num_kv_heads, config.head_dim)
        return (torch.randn(shape, generator=g) * spread).half().to(device)

    q = torch.randn(
        (len(lengths), config.num_kv_heads, config.queries_per_kv_head, config.head_dim),
        generator=g,
    )
    blocks = torch.stack([torch.randperm(num_blocks, generator=g)[:width] for _ in lengths])
    for row, n in zip(blocks, lengths, strict=True):
        row[-(-n // BLOCK) :] = 0  # the scheduler pads short tables with block 0
    return (
        (q * spread).half().to(device),
        pool(),
        pool(),
        blocks.int().to(device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
    )


def reference(args) -> torch.Tensor:
    q, keys, values, blocks, lengths = (a.cpu() for a in args)
    return GatherAttention(BLOCK)(q.float(), keys.float(), values.float(), blocks, lengths)


CASES = {
    "one token": ([1], 1.0),
    "chunk edges": ([32, 33, 128, 129], 1.0),
    "very different lengths": ([1, 260, 17], 1.0),
    "one score dominates": ([90, 45], 4.0),
}


@needs_metal
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_metal_kernel_matches_reference(shape, name):
    args = case(SHAPES[shape], *(CASES[name][:1]), "mps", CASES[name][1])
    actual = MetalAttention(SHAPES[shape], BLOCK)(*args).cpu().float()
    torch.testing.assert_close(actual, reference(args), atol=4e-3 * CASES[name][1], rtol=2e-3)


@pytest.fixture(scope="module")
def emulated(tmp_path_factory):
    """The CUDA kernel compiled for the CPU, one library per shape."""
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("needs a C++20 compiler")
    out = tmp_path_factory.mktemp("emulator")
    source = HERE.parent / "src/flux/paged_attention.cu"
    libraries = {}
    for shape, config in SHAPES.items():
        library = out / f"{shape}.so"
        flags = ["-std=c++20", "-O2", "-w", "-shared", "-fPIC", f'-DKERNEL_FILE="{source}"']
        defines = kernel_defines(config, BLOCK)
        emulator = str(HERE / "cuda_emulator/emulate.cpp")
        subprocess.run([compiler, *flags, *defines, emulator, "-o", str(library)], check=True)
        libraries[shape] = ctypes.CDLL(str(library))
    return libraries


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_emulated_cuda_kernel_matches_reference(emulated, shape, name):
    args = case(SHAPES[shape], *(CASES[name][:1]), "cpu", CASES[name][1])
    actual = CudaAttention.call(emulated[shape], *args, stream=None).float()
    torch.testing.assert_close(actual, reference(args), atol=4e-3 * CASES[name][1], rtol=2e-3)


def find_clang() -> str | None:
    for path in ("/opt/homebrew/opt/llvm/bin/clang", shutil.which("clang")):
        if path and Path(path).exists():
            targets = subprocess.run([path, "--print-targets"], capture_output=True, text=True)
            if "nvptx64" in targets.stdout:
                return path
    return None


@pytest.mark.skipif(find_clang() is None, reason="needs a clang that can target NVIDIA GPUs")
def test_cuda_kernel_compiles_for_a_t4(tmp_path):
    out = tmp_path / "kernel.ptx"
    subprocess.run(
        [find_clang(), "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib"]
        + [
            "--cuda-gpu-arch=sm_75",
            "--cuda-feature=+ptx63",
            "-std=c++17",
            "-O3",
            "-fdeclspec",
            "-S",
            "-o",
            str(out),
        ]
        + ["-include", str(HERE / "cuda_emulator/device_stub.h")]
        + [*kernel_defines(QWEN2_5_1_5B, BLOCK), str(HERE.parent / "src/flux/paged_attention.cu")],
        check=True,
    )
    ptx = out.read_text()
    assert ".target sm_75" in ptx
    # Spilling the accumulators to memory would undo the point of keeping them in registers.
    assert "st.local" not in ptx
