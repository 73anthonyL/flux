"""Writes ordinary web pages for `flux.gptq` to learn from: the beginning of C4's validation split.

    python bench/calibration_text.py --out c4.txt

C4 is what the GPTQ paper used. It has nothing to do with the text that quality.py tests on.
"""

import argparse
import json
import zlib
from pathlib import Path

from fetch import fetch

C4 = (
    "https://huggingface.co/datasets/allenai/c4/resolve/"
    "1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00000-of-00008.json.gz"
)
SHA256 = "008840128f00d6382c21ee132713623e0cdfc1c5e7d4d54ec0481a2db8a6c3de"
BYTES = 4_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = fetch(C4, "c4/validation_begin.json.gz", SHA256, first=BYTES).read_bytes()
    lines = (
        zlib.decompressobj(wbits=31).decompress(data).split(b"\n")[:-1]
    )  # the last one is cut off
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n\n".join(json.loads(line)["text"] for line in lines))


if __name__ == "__main__":
    main()
