"""Draws the pictures of the documentation from the published measurements.

    python bench/charts.py

Every picture is written twice, for GitHub's light and dark pages.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
WIDTH = 760
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
COLORS = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "second": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "flux": "#257de0",
        "other": "#f47230",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "second": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "flux": "#338ced",
        "other": "#e76624",
    },
}


def text(x: float, y: float, words: str, color: str, size: int = 12, more: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" {more}>{words}</text>'


def line(x1: float, y1: float, x2: float, y2: float, color: str) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
        'stroke-width="1"/>'
    )


def picture(height: int, title: str, subtitle: str, legend: dict, body: list[str], c: dict) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" font-family="{FONT}" role="img" aria-label="{title}">',
        f'<rect width="{WIDTH}" height="{height}" fill="{c["surface"]}"/>',
        text(16, 28, title, c["text"], 16, 'font-weight="600"'),
        text(16, 48, subtitle, c["second"]),
    ]
    x = 16.0
    for name, color in legend.items():
        parts.append(f'<rect x="{x}" y="62" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(text(x + 16, 71, name, c["text"]))
        x += 16 + 7 * len(name) + 20
    return "\n".join([*parts, *body, "</svg>\n"])


def bar(x: float, y: float, length: float, thick: float, color: str) -> str:
    """Square where it starts and round where it ends."""
    r = min(4.0, length)
    return (
        f'<path d="M{x:.1f} {y:.1f}h{length - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}'
        f'v{thick - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{length - r:.1f}z" '
        f'fill="{color}"/>'
    )


def attention(c: dict) -> str:
    rows = json.loads((ROOT / "results/t4_run2/attention.json").read_text())["one_layer"]
    left, right, top, band, thick = 128, WIDTH - 56, 92, 38, 13
    bottom = top + band * len(rows)
    scale = (right - left) / 1000  # pixels per microsecond
    body = []
    for tick in range(0, 1001, 200):
        x = left + tick * scale
        body.append(line(x, top, x, bottom, c["axis"] if tick == 0 else c["grid"]))
        body.append(text(x, bottom + 18, f"{tick:,}", c["second"], more='text-anchor="middle"'))
    body.append(text(left, bottom + 38, "Microseconds for one layer", c["second"]))
    for i, row in enumerate(rows):
        y = top + i * band + (band - 2 * thick - 2) / 2
        name = f"{row['requests']} × {row['longest']:,}"
        body.append(text(left - 10, y + thick + 5, name, c["text"], more='text-anchor="end"'))
        pairs = ((row["copying_s"], c["other"]), (row["in_place_s"], c["flux"]))
        for seconds, color in pairs:
            length = 1e6 * seconds * scale
            body.append(bar(left, y, length, thick, color))
            body.append(text(left + length + 6, y + 10.5, f"{1e6 * seconds:.0f}", c["second"], 11))
            y += thick + 2
    return picture(
        bottom + 52,
        "Reading the KV cache in place, against copying it first",
        "Attention on a Tesla T4, for batches of requests × tokens of the longest history",
        {"Copying the blocks, then PyTorch": c["other"], "flux's CUDA kernel": c["flux"]},
        body,
        c,
    )


def adapters(c: dict) -> str:
    rows = json.loads((ROOT / "results/m1_adapters.json").read_text())["rows"]
    left, right, top, bottom = 56, WIDTH - 200, 72, 312
    across = {v: left + (right - left) * v / 16 for v in [0, *(r["versions"] for r in rows)]}

    def up(seconds: float) -> float:
        return bottom - (bottom - top) * 1e3 * seconds / 600

    body = []
    for tick in range(0, 601, 200):
        y = up(tick / 1e3)
        body.append(line(left, y, right, y, c["axis"] if tick == 0 else c["grid"]))
        body.append(text(left - 8, y + 4, str(tick), c["second"], more='text-anchor="end"'))
    for row in rows:
        x = across[row["versions"]]
        words = str(row["versions"])
        body.append(text(x, bottom + 18, words, c["second"], more='text-anchor="middle"'))
    body.append(text(left, bottom + 38, "Versions that the 16 requests want", c["second"]))
    lines = {
        "one_version_after_the_other_s": ("One after the other", c["other"]),
        "mixed_step_s": ("All in one batch", c["flux"]),
    }
    for key, (name, color) in lines.items():
        points = [(across[r["versions"]], up(r[key])) for r in rows]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        body.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for x, y in points:
            body.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" '
                f'stroke="{c["surface"]}" stroke-width="2"/>'
            )
        x, y = points[-1]
        body.append(text(x + 12, y + 4, f"{name}, {1e3 * rows[-1][key]:.0f} ms", c["text"]))
    return picture(
        bottom + 52,
        "Sixteen requests for up to sixteen LoRA versions",
        "Milliseconds until each of them has its next token, Qwen2.5-0.5B on an M1",
        {},  # each line has its name at its end
        body,
        c,
    )


def main() -> None:
    folder = ROOT / "docs/images"
    folder.mkdir(exist_ok=True)
    for draw in (attention, adapters):
        for mode, colors in COLORS.items():
            (folder / f"{draw.__name__}_{mode}.svg").write_text(draw(colors))


if __name__ == "__main__":
    main()
