"""Time-aligned training examples and observation-only seasonal baselines."""

from __future__ import annotations

import hashlib
import itertools
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .archive import STATES, catalog
from .coverage import HORIZON, NATIONAL
from .observations import BALLOON_LAG, LEVELS, PROCESSED, SURFACE, UPPER, hour, instant

LOG = logging.getLogger(__name__)
LAGS = np.array([0, 1, 3, 6, 12, 24, 48])
UPPER_LAGS = np.array([0, 1, 2])
UPPER_STEPS = np.arange(1, HORIZON // 12 + 3)
FORECAST_HOURS = np.arange(HORIZON + 1)
N_COEF = 19
GAUGE_QC = "routine-95-monthly-v1"


def gauge_targets(surface: np.ndarray, start: int) -> np.ndarray:
    """Qualify historical targets using coverage alone, within the training split.

    Some older station-months contain mostly positive or trace amounts and
    lack reports in dry weather. A usable month has at least two weeks of
    routine temperature reports and gauges in at least 95% of those reports.
    This mask is never used for initialization or inferred from future inputs.
    """
    hours = np.arange(start, start + len(surface))
    dates = hours.astype("datetime64[h]").astype("datetime64[M]")
    cuts = np.r_[0, 1 + np.flatnonzero(dates[1:] != dates[:-1]), len(hours)]
    result = np.empty(surface.shape[:2], bool)
    for first, end in itertools.pairwise(cuts):
        part = surface[first:end]
        routine = np.isfinite(part[..., 0]).sum(0)
        gauges = np.isfinite(part[..., 8]).sum(0)
        result[first:end] = (routine >= 14 * 24) & (gauges * 20 >= 19 * routine)
    return result


def basis(t: np.ndarray) -> np.ndarray:
    """Annual and diurnal harmonics including seasonal changes in daily range."""
    if np.ndim(t) == 1 and len(t) >= 64 and np.all(t == t[0]):
        # A map batch has one valid time shared by every cell. Reuse exactly
        # the same basis without evaluating millions of identical trig calls.
        return np.broadcast_to(basis(t[:1]), (len(t), N_COEF))
    a = (np.asarray(t, np.float64) / (24 * 365.2425)) * (2 * np.pi)
    d = (t % 24 - 18) * (np.pi / 12)
    daily = [np.cos(d), np.sin(d), np.cos(2 * d), np.sin(2 * d)]
    annual = [np.cos(a), np.sin(a)]
    return np.stack(
        [
            np.ones_like(d),
            *annual,
            np.cos(2 * a),
            np.sin(2 * a),
            *daily,
            np.cos(3 * d),
            np.sin(3 * d),
            *(x * y for x in annual for y in daily),
        ],
        axis=-1,
    ).astype(np.float32)


def coordinates(sites: list[dict]) -> np.ndarray:
    return np.array([[s["lon"], s["lat"], s["z"]] for s in sites], np.float32)


def target_ids(sites: list[dict], in_state: bool = False) -> np.ndarray:
    """Include a halo for interpolation at state boundaries, never for public queries."""
    if NATIONAL:
        from .national_grid import site_ids

        return site_ids(sites, in_state)
    return np.array(
        [
            i
            for i, s in enumerate(sites)
            if s["state"] in STATES or (not in_state and -106 <= s["lon"] <= -87 and 34.5 <= s["lat"] <= 45)
        ],
        dtype=np.int64,
    )


def surface_history(start: int, end: int, folder: Path = PROCESSED) -> np.ndarray:
    """Load a closed interval, preserving exact-on-the-hour New Year reports."""
    n = len(catalog()["surface"])
    data = np.full((end - start + 1, n, len(SURFACE)), np.nan, np.float16)
    for year in range(instant(start).year, instant(end).year + 1):
        year_data = np.load(folder / f"surface-{year}.npy", mmap_mode="r")
        if year_data.shape[1:] != data.shape[1:]:
            raise ValueError("Observation inventory changed")
        offset = hour(datetime.fromisoformat(f"{year}-01-01T00:00Z")) - start
        first, last = max(0, offset), min(len(data), offset + len(year_data))
        if offset >= 0:
            data[first] = np.where(np.isfinite(year_data[0]), year_data[0], data[first])
            first += 1
        data[first:last] = year_data[first - offset : last - offset]
    return data


def training_surface(start: int, end: int, folder: Path = PROCESSED) -> np.ndarray:
    """Share long training archives read-only across ensemble members.

    Keep the storm-season processing and web workers free to reclaim these
    pages without swapping private copies of the same multi-year data.
    """
    if (end - start) < 24 * 730:
        return surface_history(start, end, folder)
    files = [folder / f"surface-{year}.npy" for year in range(instant(start).year, instant(end).year + 1)]

    def identity() -> str:
        stamp = [(p.name, stat.st_size, stat.st_mtime_ns, stat.st_ino) for p in files if (stat := p.stat())]
        return hashlib.sha256(repr((start, end, stamp, SURFACE)).encode()).hexdigest()[:20]

    token = identity()
    path = folder / f"fit-{token}.npy"
    shape = (end - start + 1, len(catalog()["surface"]), len(SURFACE))
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.part")
        try:
            output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
            for first in range(start, end + 1, 24 * 91):
                last = min(end, first + 24 * 91 - 1)
                output[first - start : last - start + 1] = surface_history(first, last, folder)
            output.flush()
            del output
            if token != identity():
                raise ValueError("Observations changed while assembling the training archive")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    source = np.load(path, allow_pickle=False, mmap_mode="r")
    if source.shape != shape or source.dtype != np.float16:
        raise ValueError("Incompatible shared training data")
    return source


def upper_history(start: int, end: int, folder: Path = PROCESSED) -> np.ndarray:
    sites = catalog()["balloons"]
    data = np.full(
        (end // 12 - start // 12 + 1, len(sites), len(LEVELS), len(UPPER)),
        np.nan,
        np.float32,
    )
    for j, site in enumerate(sites):
        path = folder / f"{site['id']}.npz"
        if not path.exists():
            LOG.warning("No archive yet for %s", site["id"])
            continue
        with np.load(path) as archive:
            index = archive["hours"] // 12 - start // 12
            good = (index >= 0) & (index < len(data))
            data[index[good], j] = archive["values"][good]
    return data


def temperature_normals(data: np.ndarray, start: int, locations: np.ndarray) -> np.ndarray:
    """Least-squares station normals, fit strictly inside the training split."""
    n = len(locations)
    coef = np.zeros((n, 2, N_COEF), np.float32)
    grams = np.zeros((n, 2, N_COEF, N_COEF), np.float64)
    rhs = np.zeros_like(coef, np.float64)
    # Relatively prime to both 12 and 24, spreads the fit across all local hours.
    for offset in range(0, len(data), 5 * 2048):
        sample = np.arange(offset, min(offset + 5 * 2048, len(data)), 5)
        x = basis(start + sample)
        y = np.asarray(data[sample, :, :2], dtype=np.float32).reshape(len(x), -1)
        w = np.isfinite(y).astype(np.float32)
        gram = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
        grams += (w.T @ gram).reshape(grams.shape)
        rhs += (np.nan_to_num(y).T @ x).reshape(rhs.shape)
    for channel in range(2):
        good = grams[:, channel, 0, 0] >= min(3000, len(data) // 12)
        if not good.any():
            raise ValueError("Insufficient station observations to estimate normals")
        design = grams[good, channel] + np.eye(N_COEF) * 0.1
        coef[good, channel] = np.linalg.solve(design, rhs[good, channel, :, None])[..., 0]
        for j in np.flatnonzero(~good):
            diff = (locations[good] - locations[j]) * [86, 111, 0.12]
            coef[j, channel] = coef[good, channel][np.argmin(np.sum(diff**2, axis=-1))]
    return coef


@dataclass
class Window:
    """Arrays use UTC hour × time offset × station order. No future observations."""

    hours: np.ndarray
    surface: np.ndarray
    upper: np.ndarray

    @property
    def age(self) -> np.ndarray:
        return (self.hours - BALLOON_LAG) % 12 + BALLOON_LAG


@dataclass
class History:
    """The split boundary applies to targets, not just to issue timestamps."""

    start: int
    surface: np.ndarray
    upper: np.ndarray

    @classmethod
    def load(cls, start: int, end: int) -> History:
        return cls(start, surface_history(start, end), upper_history(start, end))

    @property
    def end(self) -> int:
        return self.start + len(self.surface) - 1

    def inputs(self, hours: np.ndarray) -> Window:
        time_idx = hours[:, None] - self.start - LAGS
        radios = (hours[:, None] - BALLOON_LAG) // 12 - self.start // 12 - UPPER_LAGS
        if time_idx.min() < 0 or radios.min() < 0 or time_idx.max() >= len(self.surface):
            raise ValueError("Missing observation window")
        return Window(hours, self.surface[time_idx].astype(np.float32), self.upper[radios])

    def labels(self, hours: np.ndarray, lead: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ti = hours[:, None] - self.start + lead
        ci = (hours[:, None] - BALLOON_LAG) // 12 - self.start // 12 + UPPER_STEPS
        if ti.min() < 0 or ti.max() >= len(self.surface) or ci.min() < 0 or ci.max() >= len(self.upper):
            raise ValueError("Targets cross split boundary")
        return self.surface[ti[:, :, None], q].astype(np.float32), self.upper[ci]
