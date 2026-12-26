"""Bounded workers for independent map layers after ordered time integration.

The publisher owns accumulations and writes column anchors sequentially. Linux
workers inherit a single immutable hour via copy on write. Each worker owns
its maps, its slice of the numerical files, and a small receipt file. Only
the publisher updates the index, and only after checking every child.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from .coverage import HORIZON, NATIONAL

if TYPE_CHECKING:
    from .products import Hour
    from .profiles import Columns
    from .render import Maps
    from .winter import SnowWindows

LOG = logging.getLogger(__name__)


def release_specialist_memory() -> None:
    """Return freed F00–60 work buffers before the larger render pool forks."""
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)
        LOG.info("Returned unused forecast heap pages before F61")


def tail_memory_available(root: Path = Path("/sys/fs/cgroup/system.slice/weather-plains.service")) -> bool:
    """Reserve a late worker's writable pages, excluding reclaimable file cache."""
    try:
        high = int((root / "memory.high").read_text())
        stats = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
        used = sum(int(stats[k]) for k in ("anon", "shmem", "kernel"))
    except (OSError, ValueError, KeyError):
        # Private previews and non-systemd hosts retain their configured limit.
        return True
    # A late worker reached 3.3 GiB private dirty on the 22Z continental grid.
    return high - used >= 3584 * 1024**2


class RenderHours:
    def __init__(
        self, folder: Path, maps: Maps, now: int, ready: Callable[[int], None], columns: Columns | None
    ) -> None:
        self.folder, self.maps = folder, maps
        self.now, self.ready, self.columns = now, ready, columns
        self.limit = int(os.environ.get("WX_PLAINS_WORKERS", "1")) if NATIONAL else 1
        self.tail_limit = (
            int(os.environ.get("WX_PLAINS_TAIL_WORKERS", self.limit)) if self.limit > 1 else self.limit
        )
        if not 1 <= self.limit <= self.tail_limit <= 5:
            raise ValueError("Invalid forecast render capacity")
        self.active: dict[int, int] = {}
        self.complete: set[int] = set()
        self.winter: SnowWindows | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind, value, traceback) -> None:
        try:
            if kind is None:
                while self.active:
                    self._collect()
                for hours in self.maps.writer.hours.values():
                    hours.sort()
        finally:
            for pid in self.active:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for pid in self.active:
                os.waitpid(pid, 0)

    def _receipt(self, h: int) -> Path:
        return self.folder / f"frame-{h}.json"

    def _collect(self) -> None:
        while True:
            for pid in list(self.active):
                done, status = os.waitpid(pid, os.WNOHANG)
                if not done:
                    continue
                h = self.active.pop(pid)
                if status:
                    raise RuntimeError(f"F{h:02d} render failed ({os.waitstatus_to_exitcode(status)})")
                receipt = self._receipt(h)
                keys, cities, estimates = json.loads(receipt.read_text())
                receipt.unlink()
                for key in keys:
                    self.maps.writer.hours.setdefault(key, []).append(h)
                for key, values in cities.items():
                    self.maps.cities.frames.setdefault(key, {})[h] = values
                for key, values in estimates.items():
                    self.maps.cities.terrain.setdefault(key, {})[h] = values
                self.complete.add(h)
                self.ready(len(self.complete))
                return
            time.sleep(0.08)

    def wait_for_slot(self, h: int) -> None:
        """Wait for capacity before allocating another national map frame."""
        while self.active:
            # Specialist children inherit the larger time-history arrays.
            # Wait for them to finish before using an extra late-hour slot.
            tail = h > HORIZON and all(k > HORIZON for k in self.active.values())
            if len(self.active) < (self.tail_limit if tail else self.limit):
                if not tail or len(self.active) < self.limit or tail_memory_available():
                    return
                LOG.info("Waiting for a late render to release memory before F%02d", h)
            self._collect()

    def submit(self, h: int, frame: Hour, ground: np.ndarray | None, upper: np.ndarray) -> None:
        def compute() -> None:
            if frame.comparisons:
                from .comparison import calculate

                if self.columns is None or ground is None:
                    raise ValueError("Comparison maps require upper-air columns")
                warmest = np.empty(len(ground), np.float32) if self.winter is not None and h else None
                frame.fields.update(self.columns.compute(
                    self.now + h, ground, upper, comparisons=True, warmest=warmest, inflow=frame.inflow,
                    reflectivity=frame.fields.get("reflectivity"),
                ))
                if self.winter is not None and warmest is not None:
                    self.winter.update(h, frame.fields, frame.previous_wet_bulb, warmest)
                calculate(h, frame, ground, upper)
            elif self.columns is not None:
                frame.fields.update(self.columns.compute(self.now + h, ground, upper))
            if NATIONAL and ground is not None and "gh_850mb" in frame.fields:
                from .pressure_display import PressureDisplay

                self.maps.render(h, frame, PressureDisplay.from_forecast(ground, upper))
            else:
                self.maps.render(h, frame)
            if not h % 6:
                LOG.info("Rendered F%02d with %d layers", h, len(frame.fields))

        if self.limit == 1:
            compute()
            self.ready(h + 1)
            return
        self.wait_for_slot(h)
        child = os.fork()
        if child:
            self.active[child] = h
            return
        try:
            self.maps.writer.hours = {}
            self.maps.cities.frames = {}
            self.maps.cities.terrain = {}
            compute()
            keys = list(self.maps.writer.hours)
            values = {k: frames[h] for k, frames in self.maps.cities.frames.items()}
            estimates = {k: frames[h] for k, frames in self.maps.cities.terrain.items()}
            self._receipt(h).write_text(json.dumps([keys, values, estimates], allow_nan=False))
        except BaseException:
            LOG.exception("Failed to render F%02d", h)
            os._exit(1)
        os._exit(0)
