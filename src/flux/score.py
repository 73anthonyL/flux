"""What visitors did to the demo, remembered while its GPU is switched off.

Every start of the demo writes a file of its own, and the score is the sum of all files. So two
demos that run at the same time for a moment cannot overwrite what the other one has counted.
"""

from __future__ import annotations

import json
import os
import statistics
import time
import uuid
from collections.abc import Callable
from pathlib import Path

COUNTS = ("kills", "answers", "rescued", "lost", "left", "crowds", "visits")
"""Every one of the `crowds` asked for 16 of the `answers`. The `visits` are addresses that pressed
a button, each counted once until the page's own machine is switched off."""


def day_of(moment: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(moment))


def read(folder: Path) -> list[dict]:
    """All files. One that cannot be read is left out, because a page without it is better than
    no page."""
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            found.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return found


def total(parts: list[dict], hours: float | None = None, now: float | None = None) -> dict:
    """The sum, for the page. `hours` is how long the demo may run per day, in UTC."""
    today = day_of(time.time() if now is None else now)
    pauses = [pause for part in parts for pause in part["pauses"]]
    ran = sum(part["days"].get(today, 0.0) for part in parts)
    return {name: sum(part.get(name, 0) for part in parts) for name in COUNTS} | {
        "since": min((part["since"] for part in parts), default=today),
        "pause_median": statistics.median(pauses) if pauses else None,
        "pause_longest": max(pauses, default=None),
        "hours_today": ran / 3600,
        "open": hours is None or ran < 3600 * hours,
    }


class Score:
    """The counts of this start, and the sum with all others."""

    def __init__(
        self,
        folder: Path | None = None,
        hours: float | None = None,
        clock: Callable[[], float] = time.time,
        gpu: bool = True,
    ) -> None:
        """`gpu` is whether this runs on the machine with the GPU, whose time is counted."""
        self.hours, self.clock, self.gpu = hours, clock, gpu
        self.path = folder and folder / f"{uuid.uuid4().hex}.json"
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        self.others = read(folder) if folder else []
        self.mine: dict = dict.fromkeys(COUNTS, 0)
        self.mine |= {"since": day_of(clock()), "pauses": [], "days": {}}
        self.counted = clock()

    def add(self, name: str) -> None:
        self.mine[name] += 1

    def total(self) -> dict:
        self._pass()
        return total([*self.others, self.mine], self.hours, self.clock())

    def written(self) -> str:
        self._pass()
        return json.dumps(self.mine)

    def save(self, text: str) -> None:
        """Takes what `written` gave, because the counts may change while the disk is slow."""
        if self.path:
            new = self.path.with_suffix(".new")
            new.write_text(text)
            os.replace(new, self.path)  # so that nobody ever reads half a file

    def _pass(self) -> None:
        """Count the time since the last call. The GPU costs the same with and without work."""
        now = self.clock()
        days = self.mine["days"]
        if self.gpu:
            days[day_of(now)] = days.get(day_of(now), 0.0) + max(0.0, now - self.counted)
        self.counted = now
