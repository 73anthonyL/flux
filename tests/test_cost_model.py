from dataclasses import astuple, replace

import pytest

from flux.config import QWEN2_5_1_5B as MODEL
from flux.cost_model import CostModel, Hardware, StepShape, fit

TRUE = Hardware(
    compute=30e12, memory=240e9, step_overhead=7e-3, chunk_overhead=4e-3, attention=4e12
)


def step(decodes=0, context=0, *chunks):
    return StepShape(decodes, context, decodes * context, chunks, decodes + len(chunks))


STEPS = [step(b, c) for b in (1, 8, 64) for c in (64, 1024)]
STEPS += [step(0, 0, (n, c)) for n in (64, 256, 512) for c in (512, 1024, 2048)]
STEPS += [step(16, 512, (256, 1024)), step(4, 512, (64, 256), (128, 2048))]


def test_fit_finds_the_constants_that_made_the_steps():
    measured = [CostModel(MODEL, TRUE).step_time(s) for s in STEPS]
    found = fit(MODEL, TRUE.compute, TRUE.memory, STEPS, measured)
    assert astuple(found) == pytest.approx(astuple(TRUE), rel=0.02)


def test_fit_without_prompts_leaves_their_constants_open():
    steps = [s for s in STEPS if not s.chunks]
    measured = [CostModel(MODEL, TRUE).step_time(s) for s in steps]
    found = fit(MODEL, TRUE.compute, TRUE.memory, steps, measured)
    assert found.step_overhead == pytest.approx(TRUE.step_overhead)
    assert (found.chunk_overhead, found.attention) == (0.0, None)


def test_attention_rate_matters_only_for_prompts_and_grows_with_history():
    slow, same = CostModel(MODEL, TRUE), CostModel(MODEL, replace(TRUE, attention=None))
    assert slow.step_time(step(16, 1024)) == same.step_time(step(16, 1024))
    extra = [
        slow.step_time(s) - same.step_time(s)
        for s in (step(0, 0, (512, 1024)), step(0, 0, (512, 2048)))
    ]
    assert 0 < extra[0] < extra[1]
