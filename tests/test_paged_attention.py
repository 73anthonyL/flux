"""Every attention kernel against the portable version, on histories of awkward lengths."""

import ctypes
import re
import shutil
import subprocess
from dataclasses import replace
from functools import partial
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


def check(kernel, config, name: str, device: str) -> None:
    lengths, spread = CASES[name]
    args = case(config, lengths, device, spread)
    actual = kernel(*args).cpu().float()
    torch.testing.assert_close(actual, reference(args), atol=4e-3 * spread, rtol=2e-3)


@needs_metal
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_metal_kernel_matches_reference(shape, name):
    check(MetalAttention(SHAPES[shape], BLOCK), SHAPES[shape], name, "mps")


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)
@pytest.mark.parametrize("target_blocks", [1, 320])  # never split, and split when possible
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_cuda_kernel_matches_reference(shape, name, target_blocks):
    kernel = CudaAttention(SHAPES[shape], BLOCK, target_blocks=target_blocks)
    check(kernel, SHAPES[shape], name, "cuda")


@pytest.fixture(scope="module")
def emulated(tmp_path_factory):
    """The CUDA kernel compiled for the CPU, one library per shape."""
    out = tmp_path_factory.mktemp("emulator")
    probe = out / "probe.cpp"
    probe.write_text("float f(_Float16 x) { return x; }")
    for compiler in filter(None, map(shutil.which, ("clang++", "g++"))):
        command = [compiler, "-c", str(probe), "-o", str(out / "probe.o")]
        if subprocess.run(command, capture_output=True).returncode == 0:
            break
    else:
        pytest.skip("needs a C++ compiler with _Float16, such as g++ 13")
    source = HERE.parent / "src/flux/paged_attention.cu"
    libraries = {}
    for shape, config in SHAPES.items():
        library = out / f"{shape}.so"
        flags = ["-std=c++17", "-O2", "-w", "-shared", "-fPIC", f'-DKERNEL_FILE="{source}"']
        defines = [*kernel_defines(config, BLOCK), "-DAHEAD=8"]
        emulator = str(HERE / "cuda_emulator/emulate.cpp")
        subprocess.run([compiler, *flags, *defines, emulator, "-o", str(library)], check=True)
        libraries[shape] = ctypes.CDLL(str(library))
    return libraries


@pytest.mark.parametrize("splits", [1, 3, 7])  # with 7, some splits have no tokens at all
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", CASES)
def test_emulated_cuda_kernel_matches_reference(emulated, shape, name, splits):
    kernel = partial(CudaAttention.call, emulated[shape], splits=splits, stream=None)
    check(kernel, SHAPES[shape], name, "cpu")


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
    flags = "-x cuda --cuda-device-only -nocudainc -nocudalib -fdeclspec -std=c++17 -O3 -S"
    target = ["--cuda-gpu-arch=sm_75", "--cuda-feature=+ptx63"]
    header = ["-include", str(HERE / "cuda_emulator/device_stub.h")]
    source = str(HERE.parent / "src/flux/paged_attention.cu")
    defines = [*kernel_defines(QWEN2_5_1_5B, BLOCK), "-DAHEAD=8"]
    subprocess.run(
        [find_clang(), *flags.split(), *target, *header, *defines, source, "-o", str(out)],
        check=True,
    )
    ptx = out.read_text()
    assert ".target sm_75" in ptx
    # Spilling the accumulators to memory would undo the point of keeping them in registers.
    assert "st.local" not in ptx
    # Loading float16 values one at a time would make load instructions the bottleneck.
    assert re.search(r"ld\.global(\.nc)?\.v[24]\.", ptx)
    assert not re.search(r"ld\.global(\.nc)?\.[a-z]16\b", ptx)
