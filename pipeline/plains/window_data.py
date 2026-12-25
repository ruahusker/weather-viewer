"""Complete, same-radar sequences of six hourly NEXRAD base sweeps.

Use 01 through 24 UTC plus five scans into the next day. This covers windows
ending at 06 UTC through the following 05 UTC and keeps the early evening
represented. A missing scan invalidates every window that would use it.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .coverage import HORIZON
from .observations import hour
from .pack_sensors import FEATURES, context, geometry, nearby
from .radar_history import HALF, OVERNIGHT, chosen_site
from .reforecast import HOURS, Replay
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
LEADS = np.r_[6, 9, np.arange(12, HORIZON + 1, 6)]
LIMITS = np.array([35, 45], np.int16)
DTYPE = np.dtype(
    [
        ("start", "<i4"),
        ("lead", "<i2"),
        ("site", "<i2"),
        ("early", "<f2", 18),
        ("late", "<f2", 18),
        ("peak", "<i2"),
    ]
)


def maxima(hours: np.ndarray, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the maximum of six hourly neighborhood measurements for each window."""
    if len(hours) != len(returns) or np.any(np.diff(hours) <= 0):
        raise ValueError("Invalid hourly sweep sequence")
    if len(hours) < 6:
        return hours[:0], returns[:0]
    valid = hours[5:] - hours[:-5] == 5
    windows = np.lib.stride_tricks.sliding_window_view(returns, 6, axis=0)
    return hours[5:][valid], np.max(windows[valid], axis=-1)


def extension(
    path: Path, day: int, ids: np.ndarray, coords: np.ndarray, expected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from .observations import instant

    with np.load(path, allow_pickle=False) as src:
        site = chosen_site(instant(day).date())
        if str(src["site"]) != site:
            raise ValueError("Night sweeps use a different site")
        valid, first, last = src["times"].T
        if not len(valid):
            return valid, np.empty((0, len(expected)))
        times = valid // 3600
        if (
            np.any(valid % 3600)
            or np.any(times < day + 25)
            or np.any(times > day + 29)
            or np.any(first > last)
            or np.any(last > valid)
            or np.any(valid - first > 900)
        ):
            raise ValueError("Incorrect overnight radar times")
        index, points = geometry(src["coords"], coords)
        grids = src["dbz"]
        if not np.array_equal(ids[index], expected) or grids.shape != (len(times), 2 * HALF, 2 * HALF):
            raise ValueError("Radar geometry changed across midnight")
        return times, nearby(grids, points)[..., 2]


def history(first: int, end: int) -> np.ndarray:
    """Associate each observed peak with the four-state pixel, never a future hour."""
    ids, coords, _ = context()
    result = np.full((end - first, len(ids)), np.nan, np.float32)
    index = np.full(ids.max() + 1, -1, np.int32)
    index[ids] = np.arange(len(ids))
    budget = TrainingBudget()
    days = nights = 0
    for path in sorted((FEATURES / "radar").glob("*.npz")):
        day = hour(datetime.strptime(path.name[:8], "%Y%m%d").replace(tzinfo=UTC))
        if day >= end or day + 29 < first:
            continue
        budget.yield_capacity()
        with np.load(path, allow_pickle=False) as src:
            if "labels" not in src:
                continue
            local = src["ids"]
            if (index[local] < 0).any():
                raise ValueError("Radar observations outside the station layout")
            times = src["at"]
            if np.any(times <= day) or np.any(times > day + 24):
                raise ValueError("Invalid time in packed radar labels")
            values = src["labels"][..., 2]
        days += 1
        extra = OVERNIGHT / path.name
        if extra.exists() and day + 25 < end:
            t, v = extension(extra, day, ids, coords, local)
            times = np.r_[times, t]
            values = np.concatenate([values, v])
            nights += int(len(t) > 0)
        t, peak = maxima(times, values)
        use = (t >= first) & (t < end)
        result[t[use, None] - first, index[local]] = peak[use]
    LOG.info(
        "Radar windows %d days, %d overnight extensions, %d station windows",
        days,
        nights,
        np.isfinite(result).sum(),
    )
    return result


def samples(replay: Replay, observations: np.ndarray) -> np.ndarray:
    """Join the endpoints of each forecast window to the corresponding six-scan maximum."""
    ids = context()[0]
    if not np.array_equal(ids, replay.ids) or observations.shape != (replay.end - replay.start, len(ids)):
        raise ValueError("Unexpected radar sample geometry")
    first, site = np.nonzero(np.isfinite(observations))
    valid = first + replay.start
    index = np.searchsorted(HOURS, LEADS)
    previous = np.searchsorted(HOURS, LEADS - 6)
    if not (np.array_equal(HOURS[index], LEADS) and np.array_equal(HOURS[previous], LEADS - 6)):
        raise ValueError("Missing endpoint forecasts")
    count = sum(int((first >= h).sum()) for h in LEADS)
    if count < 10000:
        raise ValueError("Insufficient complete radar windows")
    out = np.empty(count, DTYPE)
    budget = TrainingBudget()
    offset = 0
    for a, b, data in replay.blocks():
        budget.yield_capacity()
        for h, j, k in zip(LEADS, index, previous):
            sl = slice(*np.searchsorted(valid, [a + h, b + h]))
            when = valid[sl]
            where = site[sl]
            row = out[offset : offset + len(when)]
            issue = when - h
            row["site"] = where
            row["start"] = issue
            row["lead"] = h
            row["early"] = data[issue - a, k, where]
            row["late"] = data[issue - a, j, where]
            row["peak"] = observations[when - replay.start, where]
            offset += len(when)
    if offset != len(out):
        raise ValueError("Incomplete storm samples")
    return out
