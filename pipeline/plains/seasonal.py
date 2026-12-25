"""Observation-only reference rates for verification, isolated from forecast code.

Estimate frequencies at each station by calendar month and three-hour UTC
window, shrinking noisy rates towards the regional frequency in the same
window. Measurements come entirely from the training period.
"""

from __future__ import annotations

import numpy as np

from .observations import hour, instant
from .records import gauge_targets, surface_history

# Source channel, threshold, direction, regional prior in equivalent station hours.
EVENTS = {
    "pop": (8, 0.01, "ge", 240),
    "rain_ge010": (8, 0.10, "ge", 500),
    "rain_ge050": (8, 0.50, "ge", 1800),
    "snow": (13, 0.5, "ge", 500),
    "prob_ice": (14, 0.5, "ge", 1800),
    "thunder": (15, 0.5, "ge", 600),
    "wind30": (5, 30, "ge", 400),
    "prob_heat": (0, 90, "ge", 120),
    "prob_freeze": (0, 32, "le", 120),
    "low_visibility": (10, 3, "lt", 300),
    "low_ceiling": (11, 1, "lt", 300),
}
SLOTS = 12 * 8


def slot(times: np.ndarray) -> np.ndarray:
    """The first bin is January 00–02 UTC. Use the actual calendar including leap days."""
    month = times.astype("datetime64[h]").astype("datetime64[M]").astype(np.int64) % 12
    return month * 8 + times % 24 // 3


def observed(data: np.ndarray, key: str) -> np.ndarray:
    j, threshold, comparison, _ = EVENTS[key]
    x = data[..., j].astype(np.float32)
    if j == 8:
        x = np.round(x, 2)
    event = {"ge": np.greater_equal, "lt": np.less, "le": np.less_equal}[comparison]
    return np.where(np.isfinite(x), event(x, threshold), np.float32(np.nan)).astype(np.float32)


def rates(start: int, end: int, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Use exact station reports with no extrapolation across the training cutoff."""
    freq = np.zeros((len(EVENTS), SLOTS, len(ids)), np.int32)
    count = np.zeros_like(freq)
    first = start
    while first < end:
        stamp = instant(first)
        stop = min(hour(stamp.replace(year=stamp.year + 1, month=1, day=1, hour=0)), end)
        times = np.arange(first, stop)
        raw = surface_history(first, stop - 1)[:, ids]
        raw[..., 8][~gauge_targets(raw, first)] = np.nan
        first = stop
        # Contiguous station rows by time period for group reductions.
        slots = slot(times)
        order = np.argsort(slots)
        keys, boundaries = np.unique(slots[order], return_index=True)
        for i, name in enumerate(EVENTS):
            y = observed(raw, name)[order]
            count[i, keys] += np.add.reduceat(np.isfinite(y), boundaries, axis=0, dtype=np.int32)
            freq[i, keys] += np.add.reduceat(y > 0, boundaries, axis=0, dtype=np.int32)
    result = {}
    for i, (key, (_, _, _, prior)) in enumerate(EVENTS.items()):
        regional = count[i].sum(1, keepdims=True)
        if np.any(regional < 100):
            raise ValueError(f"Inadequate reference period for {key}")
        pooled = freq[i].sum(1, keepdims=True) / regional
        result[key] = ((freq[i] + prior * pooled) / (count[i] + prior)).astype(np.float32)
    return result


def skill(times: np.ndarray, y: np.ndarray, forecast: np.ndarray, reference: np.ndarray) -> dict:
    """Pair with observations and resample whole weeks to preserve within-storm dependence."""
    known = np.isfinite(y) & np.isfinite(forecast) & np.isfinite(reference)
    _, week = np.unique(times // 168, return_inverse=True)
    pairs = int(known.sum())
    if not pairs:
        return {"n": 0}

    def aggregate(metric: np.ndarray) -> np.ndarray:
        return np.bincount(week, weights=np.where(known, metric, 0).sum(1, dtype=np.float64))

    base = aggregate((y - reference) ** 2)
    model = aggregate((y - forecast) ** 2)
    result = {
        "n": pairs,
        "events": int(np.sum(y[known])),
        "reference": round(float(base.sum() / pairs), 9),
        "forecast": round(float(model.sum() / pairs), 9),
        "brier_skill": round(float(1 - model.sum() / base.sum()), 5) if base.sum() else None,
    }
    if np.count_nonzero(aggregate(y)) >= 8:
        idx = np.random.default_rng(391).integers(0, len(base), (1200, len(base)))
        denom = base[idx].sum(1)
        good = denom > 0
        distribution = 1 - model[idx].sum(1)[good] / denom[good]
        if len(distribution) >= 1000:
            result["interval95"] = np.quantile(distribution, [0.025, 0.975]).round(5).tolist()
    return result
