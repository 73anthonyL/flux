"""Round a model to 4 bits with the least harm to its outputs, once, and save the result.

    python -m flux.gptq --model DIR --text FILE --out DIR

Rounding each weight to the nearest number treats all errors alike. GPTQ (arXiv 2210.17323) looks at
real inputs x of a matrix and makes the error of the product W x small instead. It rounds one column
after the other, and after each it changes the columns that are still to come, so that they make up
for the error as well as they can. Columns that tend to be active together can do that for each
other.

The layers are done in order, one in memory at a time. The inputs of each come from the rounded
layers before it, so it can also correct for their errors.
"""

from __future__ import annotations

import argparse
import shutil
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

from .chat import FILES
from .config import ModelConfig
from .model import Batch, KVPool, Model, PromptChunk, rope, rope_speeds
from .paged_attention import GatherAttention
from .quantized import GROUP, FourBit, fit, nearest, pack, quantize


def compensate(weight: Tensor, moments: Tensor, damping: float = 0.01) -> FourBit:
    """Round `weight` [rows, columns] for inputs x with the sum of x x^T in `moments`, which may be
    overwritten.

    With H = `moments`, a row's error e costs e H e^T. When column j is fixed with an error, the
    best change to the later columns is that error times row j of U, over U[j, j], where
    U^T U = H^-1 and U is upper triangular.
    """
    # float64 is slow on NVIDIA's GPUs and missing on Apple's. In place and one step at a time, so
    # that no more than two of these exist at once: for a model of 7B each takes 1.4 GB.
    h = moments.float() if moments.device.type == "cuda" else moments.cpu().double()
    del moments
    h.diagonal().add_(damping * h.diagonal().mean().clamp(min=1e-12))
    h = torch.linalg.cholesky(h)
    h = torch.cholesky_inverse(h)
    u = torch.linalg.cholesky(h, upper=True)
    del h
    importance = u.diagonal().pow(-2).to(device=weight.device, dtype=torch.float32)
    u = u.div_(u.diagonal()[:, None].clone()).to(device=weight.device, dtype=torch.float32)

    parts = []
    for rows in weight.split(16384):
        w = rows.float().clone()
        numbers, scales, offsets = torch.empty_like(w), [], []
        for a in range(0, w.shape[1], GROUP):
            b = a + GROUP
            # Of the weights as they are now. An error e in column j costs (e / U[j, j])^2.
            scale, offset = fit(w[:, a:b], importance=importance[a:b])
            step, low = scale.float(), offset.float()
            errors = torch.empty_like(w[:, a:b])
            for j in range(a, b):
                numbers[:, j] = n = nearest(w[:, j, None], scale, offset)[:, 0]
                errors[:, j - a] = error = w[:, j] - (low + step * n)
                w[:, j + 1 : b] -= error[:, None] * u[j, None, j + 1 : b]
            w[:, b:] -= errors @ u[a:b, b:]
            scales.append(scale)
            offsets.append(offset)
        parts.append(pack(numbers, torch.stack(scales, 1), torch.stack(offsets, 1)))
    return FourBit.cat(parts)


class Files:
    """The tensors of a snapshot, read when they are asked for."""

    def __init__(self, path: Path) -> None:
        from safetensors import safe_open

        files = [safe_open(f, framework="pt", device="cpu") for f in path.glob("*.safetensors")]
        self.file = {name: f for f in files for name in f.keys()}  # noqa: SIM118

    def starting(self, prefix: str, device: str, dtype: torch.dtype) -> dict[str, Tensor]:
        return {
            name.removeprefix(prefix): f.get_tensor(name).to(device=device, dtype=dtype)
            for name, f in self.file.items()
            if name.startswith(prefix)
        }


def text_batch(length: int, device: str, dtype: torch.dtype) -> Batch:
    """One text from its beginning, as a chunk in the first blocks of the cache."""
    places = torch.arange(length, device=device)
    mask = torch.zeros(length, length, dtype=dtype, device=device)
    mask.masked_fill_(places > places[:, None], float("-inf"))
    chunk = PromptChunk(0, length, places.int(), mask)  # blocks of one token
    return Batch(places, places, places, None, 0, None, [chunk])


def round_layer(model: Model, here: dict[str, Tensor | FourBit], run: Callable) -> None:
    """Replaces the matrices of `here`, the weights of the only layer of `model`."""
    moments = Moments(model)
    run(model)
    del model.linear  # it leads back to `moments`, and a circle would not be freed at once
    # Matrices that share their input are joined in the model and rounded together.
    for key, joined in moments.weights.items():
        parts = {n: w for n, w in model.w.items() if n in here and inside(w, joined)}
        names = sorted(parts, key=lambda n: parts[n].storage_offset())
        rounded = compensate(joined, moments.sums.pop(key))
        here.update(zip(names, rounded.split([len(here[n]) for n in names]), strict=True))


@torch.inference_mode()
def round_model(path: Path, texts: Tensor, device: str, say=print) -> dict[str, Tensor | FourBit]:
    """All weights of the model, in main memory. `texts` [texts, tokens] should be like what the
    model will read."""
    config = ModelConfig.from_hf(path)
    dtype = torch.float32 if device == "cpu" else torch.float16
    files, length = Files(path), texts.shape[1]
    outside = files.starting("model.embed_tokens.", device, dtype)
    outside = {"model.embed_tokens.weight": outside["weight"]}
    outside["model.norm.weight"] = files.starting("model.norm.", device, dtype)["weight"]
    if not config.tie_word_embeddings:
        outside["lm_head.weight"] = files.starting("lm_head.", device, dtype)["weight"]

    single = replace(config, num_layers=1)
    pool = KVPool(single, length, 1, dtype, torch.device(device))
    batch, attention = text_batch(length, device, dtype), GatherAttention(1)
    cos, sin = rope(rope_speeds(config, batch.positions.device), batch.positions, dtype)
    states = outside["model.embed_tokens.weight"][texts.to(device)]
    result: dict[str, Tensor | FourBit] = {}

    def run(model: Model) -> Tensor:
        return torch.stack([model.layer(0, x, cos, sin, batch, pool, attention) for x in states])

    for i in range(config.num_layers):
        began, prefix = time.perf_counter(), f"model.layers.{i}."
        weights = files.starting(prefix, device, dtype)
        here = {f"model.layers.0.{name}": w for name, w in weights.items()}
        round_layer(Model(single, here | outside), here, run)
        states = run(Model(single, here | outside))
        for name, w in here.items():
            result[prefix + name.removeprefix("model.layers.0.")] = w.to("cpu")
        say(f"layer {i + 1} of {config.num_layers}: {time.perf_counter() - began:.0f} s")

    last = Model(replace(config, num_layers=0), outside)
    inputs = (last.norm(x, "model.norm.weight").float() for x in states)
    head = compensate(last.head, sum(x.T @ x for x in inputs))
    result["model.norm.weight"] = outside["model.norm.weight"]
    if config.tie_word_embeddings:
        result["model.embed_tokens.weight"] = head
    else:
        result["model.embed_tokens.weight"] = quantize(outside["model.embed_tokens.weight"])
        result["lm_head.weight"] = head
    return result


def inside(part: Tensor, whole: Tensor) -> bool:
    return (
        part.ndim == 2 and part.untyped_storage().data_ptr() == whole.untyped_storage().data_ptr()
    )


class Moments:
    """Adds up x x^T over all inputs x of each matrix of a model."""

    def __init__(self, model: Model) -> None:
        self.weights: dict[int, Tensor] = {}
        self.sums: dict[int, Tensor] = {}
        self.linear = model.linear
        model.linear = self.watch

    def watch(self, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        key, inputs = id(weight), x.float()
        self.weights[key] = weight
        self.sums[key] = self.sums.get(key, 0) + inputs.T @ inputs
        return self.linear(x, weight, bias)


def save(weights: dict[str, Tensor | FourBit], source: Path, out: Path) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    flat = {}
    for name, w in weights.items():
        if isinstance(w, FourBit):
            flat |= {f"{name}.{part}": getattr(w, part) for part in ("words", "lines")}
        else:
            flat[name] = w.half()
    save_file({n: w.contiguous().cpu().clone() for n, w in flat.items()}, out / "model.safetensors")
    for file in FILES:
        if (source / file).exists():
            shutil.copy(source / file, out / file)


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the snapshot directory")
    parser.add_argument("--text", type=Path, required=True, help="like what the model will read")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--texts", type=int, default=128)
    parser.add_argument("--length", type=int, default=1024)
    args = parser.parse_args()
    tokens = Tokenizer.from_file(str(args.model / "tokenizer.json")).encode(args.text.read_text())
    count = min(args.texts, len(tokens.ids) // args.length)
    texts = torch.tensor(tokens.ids[: count * args.length]).view(count, args.length)
    save(round_model(args.model, texts, args.device), args.model, args.out)


if __name__ == "__main__":
    main()
