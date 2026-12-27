"""The notebook for the GPU machine carries all that its tests read."""

import io
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import make_notebook  # noqa: E402


def test_the_packed_tests_need_nothing_that_is_not_packed():
    """A run on Kaggle once ended after waiting for hours, because a test compared pictures that
    were not there."""
    archive = zipfile.ZipFile(io.BytesIO(make_notebook.pack()))
    names = archive.namelist()
    assert {"src/flux/demo.html", "src/flux/kernels.cuh", "bench/calls.py"} <= {*names}
    assert "tests/test_model.py" in names and not any("__pycache__" in name for name in names)
    folders = {name.split("/")[0] for name in names}
    others = {p.name for p in ROOT.iterdir() if p.is_dir() and p.name[0] != "."} - folders
    assert {"docs", "results"} <= others
    for name in names:
        if name.startswith("tests/") and name.endswith(".py"):
            code = archive.read(name).decode()
            assert not re.search(rf"[\"'/]({'|'.join(others)})[\"'/]", code), name
