"""Do attention for requests that write and for prompts fit side by side on the GPU?

    python bench/side_by_side.py --model DIR --out results/t4_side_by_side.json

The first waits for memory and the second for arithmetic. Whole steps with one after the other, and
with both at once from two streams, launching one or the other first. On a T4 this gained nothing
(results/t4_run11/side_by_side.json), so the engine does one after the other.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import passes
import torch
from common import environment, load

from flux.model import Batch, Model
from flux.paged_attention import DecodeAttention


class SideBySide(Model):
    writing_first: bool
    side: torch.cuda.Stream

    def look_back(
        self,
        q: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        batch: Batch,
        block_size: int,
        decode_attention: DecodeAttention,
    ) -> torch.Tensor:
        if batch.decodes is None or not batch.chunks:
            return super().look_back(q, keys, values, batch, block_size, decode_attention)
        writing, reading = q[: batch.num_decodes], q[batch.num_decodes :]
        main = torch.cuda.current_stream()
        self.side.wait_stream(main)
        if not self.writing_first:
            read = self.prompt_attention(reading, keys, values, batch.chunks, block_size)
        with torch.cuda.stream(self.side):
            blocks, lengths = batch.decodes.blocks, batch.decodes.lengths
            written = decode_attention(writing, keys, values, blocks, lengths)
        if self.writing_first:
            read = self.prompt_attention(reading, keys, values, batch.chunks, block_size)
        main.wait_stream(self.side)
        return torch.cat((written, read))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="random-small")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.model, "cuda", torch.float16)
    versions = {"one after the other": model}
    for name, first in (("writing first", True), ("reading first", False)):
        versions[name] = passes.variant(
            model, SideBySide, writing_first=first, side=torch.cuda.Stream()
        )
    passes.SHAPES = [
        (4, 512, 252, 512),
        (8, 1024, 504, 1024),
        (8, 256, 504, 2048),
        (16, 1024, 496, 512),
        (64, 256, 448, 1024),
        (64, 1024, 448, 1024),
    ]
    rows = passes.whole_steps(model, versions, args.rounds, reference="one after the other")
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"steps": rows, "environment": environment("cuda")}, indent=1))


if __name__ == "__main__":
    main()
