"""What counts as a right answer in bench/gsm8k.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from gsm8k import in_box, number, solution  # noqa: E402


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so the answer is \\boxed{18}.", 18),
        ("\\boxed{3} eggs, no, \\boxed{1,234.50} dollars. That was question 7.", 1234.5),
        ("\\[ \\boxed{\\$18 \\text{ per day}} \\]", 18),
        ("\\boxed{x = \\frac{36}{2} = 18}", 18),
        ("\\boxed{-4}", -4),
        ("She has 5 apples and 12 pears", 12),
        ("It costs $1,000.", 1000),
        ("70% of it, or .5", 0.5),
        ("first \\boxed{5}, then \\boxed{6", 5),  # cut off in the middle of the second
        ("\\boxed{many} of the 9", 9),
        ("no idea", None),
        ("", None),
    ],
)
def test_the_answer_is_the_last_number_of_the_last_box(text, expected):
    assert number(text) == expected


def test_boxes_may_have_braces_inside():
    assert in_box("\\boxed{\\frac{1}{2}} and {more}") == "\\frac{1}{2}"
    assert in_box("nothing") is None and in_box("\\boxed{") is None


def test_the_solution_comes_after_the_marks():
    assert solution({"answer": "He pays <<2*600=1200>>1200.\n#### 1,200"}) == 1200
    assert solution({"answer": "It fell.\n#### -5"}) == -5
