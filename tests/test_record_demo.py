"""The recorder judges edits by running them, so its judgement needs a test as well."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from record_demo import EDITS, is_right, prompt_for, text_of  # noqa: E402


@pytest.mark.parametrize("edit", EDITS)
def test_an_edit_is_right_if_it_works_and_has_the_new_name(edit):
    prompt = prompt_for(edit)
    assert f"`{edit[1]}` to `{edit[2]}`" in prompt and "\\" not in prompt
    function = prompt[prompt.index("def ") :]
    renamed = re.sub(rf"\b{edit[1]}\b", edit[2], function)
    answer = f"Here it is:\n```python\n{renamed}```\nI hope this helps with def."
    assert is_right(answer, prompt, edit)
    assert not is_right(f"```python\n{function}```", prompt, edit)  # nothing was renamed
    assert not is_right(answer.replace("+ i %", "- i %"), prompt, edit)  # it does something else
    assert not is_right(answer.replace("for i in", "for i on"), prompt, edit)  # it does not run
    assert not is_right("I cannot do that.", prompt, edit)


def test_the_text_is_only_what_the_model_wrote():
    events = [[1, "worker", "127.0.0.1:1"], [2, "text", "a"], [3, "text", "b"]]
    assert text_of({"events": events}) == "ab"
