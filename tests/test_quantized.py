"""4-bit weights: the rounding, the kernels, and a model that uses them."""

import json
import re
import shutil
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from emulator import emulate, machine_code, needs_clang
from test_model import TINY, engine, hf_model, prompts

from flux.model import Model
from flux.quantized import CudaProduct, FourBit, MetalProduct, quantize, restore
from flux.scheduler import Request

metal = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="needs an NVIDIA GPU and nvcc",
)

EVEN = replace(TINY, hidden_size=96, intermediate_size=160)  # rows of whole groups


def matrix(rows: int, columns: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed)) * 0.02


def test_what_fits_in_4_bits_comes_back_exactly():
    numbers = torch.arange(16).repeat(2).repeat(6, 3).flip(1)
    weight = numbers * 0.25 - 1.5
    packed = quantize(weight)
    assert torch.equal(restore(packed).float(), weight)
    # The layout that the kernels expect: number c is in bits 4(c % 8) of word c // 8.
    for c in range(numbers.shape[1]):
        assert (packed.words[0, c // 8].item() >> 4 * (c % 8)) & 15 == numbers[0, c]


def test_rounding_is_close_and_better_than_using_the_whole_range():
    weight = matrix(50, 256)
    groups = weight.view(50, -1, 32)
    step = (groups.amax(-1) - groups.amin(-1)) / 15
    error = (restore(quantize(weight)).float() - weight).view(50, -1, 32)
    assert (error.abs().amax(-1) <= 1.5 * step).all()
    plain = (restore(quantize(weight, rounds=0)).float() - weight).view(50, -1, 32)
    assert (plain.abs().amax(-1) <= 0.51 * step).all()
    assert error.square().sum() < 0.95 * plain.square().sum()


def test_float16_weights_are_not_rounded_in_float16():
    weight = matrix(50, 256).half()
    assert torch.equal(restore(quantize(weight)), restore(quantize(weight.float())))


def test_groups_of_equal_or_tiny_weights():
    weight = torch.cat([torch.zeros(2, 32), torch.full((2, 32), 0.375), matrix(2, 32) * 1e-6], 1)
    assert (restore(quantize(weight)).float() - weight).abs().max() < 1e-6


def test_parts_of_a_matrix():
    weight = matrix(9000, 64)  # more rows than are rounded at a time
    packed = quantize(weight)
    assert packed.shape == (9000, 64) and len(packed) == 9000
    assert packed.bytes == 9000 * 64 * 5 / 8
    whole = restore(packed)
    rows = torch.tensor([8999, 3, 3])
    assert torch.equal(packed[rows], whole[rows])
    first, second = packed.split([100, 8900])
    assert torch.equal(restore(second), whole[100:])
    assert torch.equal(restore(FourBit.cat([first, second])), whole)
    with pytest.raises(ValueError, match="multiple of 32"):
        quantize(matrix(2, 48))


class Emulated(CudaProduct):
    """The CUDA kernels on the CPU."""

    def __init__(self, library, few: int) -> None:
        self.library, self.few = library, few

    def stream(self) -> None:
        return None


@pytest.fixture(scope="module")
def emulated(tmp_path_factory):
    out = tmp_path_factory.mktemp("emulator")
    return {
        (groups, rows): emulate(
            "quantized", [f"-DGROUPS={groups}", f"-DROWS={rows}"], out / f"{groups}_{rows}.so"
        )
        for groups, rows in ((4, 4), (2, 3))
    }


DEVICES = [
    "emulated 4 4",
    "emulated 2 3",
    pytest.param("mps", marks=metal),
    pytest.param("cuda", marks=nvidia),
]


@pytest.fixture(params=DEVICES)
def kernels(request, emulated):
    """A product that uses the 4-bit numbers for up to 19 tokens, and its device."""
    if request.param == "mps":
        return MetalProduct(few=19), "mps"
    if request.param == "cuda":
        return CudaProduct(few=19), "cuda"
    shape = tuple(int(n) for n in request.param.split()[1:])
    return Emulated(emulated[shape], few=19), "cpu"


@pytest.mark.parametrize("rows, columns", [(100, 256), (37, 64), (3, 32), (8, 1536)])
def test_products(kernels, rows, columns):
    product, device = kernels
    on_cpu, weight = quantize(matrix(rows, columns)), quantize(matrix(rows, columns).to(device))
    assert torch.equal(restore(weight).cpu(), restore(on_cpu))
    assert (product.restore(weight).cpu() - restore(on_cpu)).abs().max() < 1e-4
    for tokens in (1, 2, 3, 8, 19, 20):  # twenty are multiplied with the restored matrix
        x = torch.randn(tokens, columns, generator=torch.Generator().manual_seed(tokens)).half()
        exact = F.linear(x.float(), restore(on_cpu).float())
        found = product(x.to(device), weight).float().cpu()
        assert (found - exact).abs().max() < 2e-3 * exact.abs().max()


def test_a_product_with_a_part_of_a_matrix(kernels):
    # A model's matrices are joined, and the originals are views into the middle of the result.
    product, device = kernels
    _, part = quantize(matrix(40, 64).to(device)).split([24, 16])
    x = torch.randn(6, 2, 64, device=device).half()[:, 1]  # neither at the start nor contiguous
    exact = F.linear(x.float(), restore(part).float())
    assert (product(x, part) - exact).abs().max() < 2e-3 * exact.abs().max()


@needs_clang
def test_cuda_kernels_compile_for_a_t4(tmp_path):
    ptx = machine_code("quantized", ["-DGROUPS=4", "-DROWS=4"], tmp_path / "k.ptx")
    assert ptx.count(".entry") == 1 + len(CudaProduct.tiles)
    assert "st.local" not in ptx  # the sums stay in registers
    # Conversions from integers are slow on a T4.
    assert not re.search(r"cvt\.\S*f32\.[us](8|16|32)", ptx)


def save(folder, reference) -> None:
    from safetensors.torch import save_file

    weights = {k: v.clone() for k, v in reference.state_dict().items()}
    if reference.config.tie_word_embeddings:
        del weights["lm_head.weight"]
    save_file(weights, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(reference.config.to_dict()))


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=metal)])
def test_a_model_with_4_bits_does_what_its_restored_weights_do(tmp_path, device):
    save(tmp_path, hf_model(EVEN))
    model = Model.load(tmp_path, device, torch.float16, bits=4)
    assert model.dtype == torch.float16 and model.device.type == device
    matrices = {k for k, w in model.w.items() if isinstance(w, FourBit)}
    assert len(matrices) == 1 + 7 * EVEN.num_layers
    plain = {k: restore(w) if k in matrices else w.clone() for k, w in model.w.items()}
    texts = prompts(6, shared=5)
    # In float32 near ties are rare, so the outputs can be compared.
    exact = Model(EVEN, {k: w.cpu().float() for k, w in plain.items()})
    expected = engine(exact).run([Request(i, p, 12) for i, p in enumerate(texts)])
    found = engine(model).run([Request(i, p, 12) for i, p in enumerate(texts)])
    pairs = zip(
        sorted(expected.requests, key=lambda r: r.id),
        sorted(found.requests, key=lambda r: r.id),
        strict=True,
    )
    assert sum(a.output == b.output for a, b in pairs) >= 5
