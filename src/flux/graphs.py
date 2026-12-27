"""Decode steps that are launched with a single call.

With few requests, the CPU takes longer to launch the hundreds of operations of a step than the GPU
takes to run them. A CUDA graph records the launches once and repeats them all together. It always
does the same work on the same addresses. So a step is padded to one of a few shapes, and its
inputs are copied to where the graph of that shape expects them.

Only steps without prompt chunks are recorded. With a chunk, the GPU is the slower one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from .model import Batch, DecodeGroup, KVPool, Qwen2
from .paged_attention import DecodeAttention

ROWS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
WIDTHS = (256, 512, 1024, 2048, 4096)  # tokens of the longest history
Work = Callable[[], None]


class CudaRecorder:
    def __init__(self) -> None:
        self.memory = torch.cuda.graph_pool_handle()  # graphs never run at once, so they share it

    def __call__(self, work: Work) -> Work:
        work()  # whatever happens only the first time must not be recorded
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.memory):
            work()
        return graph.replay


class DecodeGraphs:
    def __init__(
        self,
        model: Qwen2,
        pool: KVPool,
        spare_block: int,
        attention: DecodeAttention,
        record: Callable[[Work], Work],
    ) -> None:
        """`spare_block` belongs to no request. The rows that pad a step write there."""
        self.model, self.pool, self.attention, self.record = model, pool, attention, record
        self.spare_block = spare_block
        self.widths = [n // pool.block_size for n in WIDTHS]
        self.steps: dict[tuple[int, int], tuple[Tensor, Work]] = {}
        shape = ROWS[-1], model.config.vocab_size
        self.logits = torch.empty(shape, dtype=model.dtype, device=model.device)

    def shape(self, rows: int, width: int) -> tuple[int, int] | None:
        """The smallest recorded shape for this many rows and blocks of the longest history."""
        fitting = [n for n in ROWS if n >= rows][:1], [n for n in self.widths if n >= width][:1]
        return (fitting[0][0], fitting[1][0]) if all(fitting) else None

    def run(
        self,
        tokens: Sequence[int],
        positions: Sequence[int],
        slots: Sequence[int],
        tables: Sequence[Sequence[int]],
        upload: Callable[[list[int]], Tensor],
        prepare: Callable[[Tensor], None] = lambda tokens: None,
    ) -> Tensor | None:
        """Logits after each token, [tokens, vocab], or None if no graph is large enough.

        `prepare` may still change the tokens once they are on the device. The result is only
        valid until the next step.
        """
        shape = self.shape(len(tokens), max(map(len, tables)))
        if shape is None:
            return None
        rows, width = shape
        padding = rows - len(tokens)
        values = [*tokens, *[0] * padding]
        values += [*positions, *[0] * padding]
        values += [*slots, *[self.spare_block * self.pool.block_size] * padding]
        values += [*(p + 1 for p in positions), *[1] * padding]
        for table in [*tables, *[[self.spare_block]] * padding]:
            values += [*table, *[0] * (width - len(table))]
        if shape not in self.steps:
            inputs = torch.zeros(len(values), dtype=torch.int32, device=self.model.device)
            self.steps[shape] = inputs, None
        inputs, replay = self.steps[shape]
        inputs.copy_(upload(values))
        prepare(inputs[: len(tokens)])
        if replay is None:
            replay = self.record(self.work(inputs, rows, width))
            self.steps[shape] = inputs, replay
        replay()
        return self.logits[: len(tokens)]

    def work(self, inputs: Tensor, rows: int, width: int) -> Work:
        tokens, positions, slots, lengths, tables = inputs.split([rows] * 4 + [rows * width])

        @torch.inference_mode()
        def work() -> None:
            batch = Batch(
                tokens=tokens,
                positions=positions,
                slots=slots.long(),
                sample=None,
                num_decodes=rows,
                decodes=DecodeGroup(tables.view(rows, width), lengths),
                chunks=[],
            )
            self.logits[:rows].copy_(self.model.forward(batch, self.pool, self.attention))

        return work

    def record_all(self, upload: Callable[[list[int]], Tensor], most_rows: int = ROWS[-1]) -> None:
        """Record every shape now, because the first use of each takes much longer."""
        slot = self.spare_block * self.pool.block_size
        for rows in ROWS[: ROWS.index(next(n for n in ROWS if n >= min(most_rows, ROWS[-1]))) + 1]:
            for width in self.widths:
                table = [self.spare_block] * width
                self.run([0] * rows, [0] * rows, [slot] * rows, [table] * rows, upload)
