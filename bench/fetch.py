"""Files that the benchmarks download once and keep."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".cache" / "flux"


def fetch(url: str, name: str, sha256: str, first: int | None = None) -> Path:
    """The path of the file, or of its `first` bytes. It has exactly this content.

    Several processes may ask for it at once. Each downloads to a name of its own and then renames
    the file, so that nobody ever reads one that is only half written.
    """
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url)
        if first is not None:
            request.add_header("Range", f"bytes=0-{first - 1}")
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{url} is not the file that the results came from")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as partial:
            partial.write(data)
        os.replace(partial.name, path)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path} is not the file that the results came from")
    return path
