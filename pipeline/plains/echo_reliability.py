"""Learn how long a cloud observation adds information to the FART atmosphere.

For each of the three products, p = air + w * (joint - air). Use one w for
all exceedance thresholds so they cannot cross. Minimize the weighted Brier
error on 2025 and resample whole UTC weeks to allow for dependent cells.
Only small per-day sufficient statistics need to stay in memory.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

import numpy as np

from . import echo_background as model
from .storm_dates import schedule
from .storm_model import HEADS, LEVELS

THRESHOLDS = (5, 20, 35)
IMPORTANCE = np.array([1, 3, 1], np.float64)
N_WEEKS = 1536
QUANTILE = 0.16


def terms(y: np.ndarray, joint: np.ndarray, air: np.ndarray) -> np.ndarray:
    """Coefficients of the excess score w²D − 2wN versus the station-only forecast."""
    if (
        joint.shape != air.shape
        or joint.shape != (*y.shape, len(LEVELS))
        or y.shape != (len(y), HEADS)
        or np.isinf(y).any()
    ):
        raise ValueError("Unaligned development case")
    k = np.searchsorted(LEVELS, THRESHOLDS)
    a, b = joint[..., k].astype("d"), air[..., k].astype("d")
    delta = a - b
    error = (y[..., None] >= THRESHOLDS) - b
    weight = np.isfinite(y[..., None]) * IMPORTANCE
    return np.stack(
        [
            (weight * lhs * rhs).sum((0, 2))
            for lhs, rhs in ((error, delta), (delta, delta), (error, error))
        ],
        axis=-1,
    )


def descending(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Weighted isotonic regression with larger lead restricted to lower or equal trust."""
    fitted = np.zeros_like(values)
    for j in range(values.shape[1]):
        blocks = []
        for h in range(len(values)):
            w = max(1e-12, support[h, j])
            blocks.append((values[h, j], w, 1))
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                a, b, n = blocks.pop()
                x, y, m = blocks.pop()
                blocks.append(((a * b + x * y) / (b + y), b + y, n + m))
        fitted[:, j] = np.repeat([t[0] for t in blocks], [t[2] for t in blocks])
    return fitted.clip(0, 1).astype("f")


def estimate(weekly: np.ndarray) -> np.ndarray:
    """Use a conservative response where weather-to-weather uncertainty is large."""
    if (
        weekly.ndim != 4
        or weekly.shape[1:] != (12, HEADS, 3)
        or len(weekly) < 16
        or not np.isfinite(weekly).all()
        or (weekly[..., 1:] < 0).any()
    ):
        raise ValueError("Insufficient weekly calibration statistics")
    leads = np.arange(1, 13)
    distance = (leads[:, None] - leads) / (1.15 + 0.10 * leads[:, None])
    kernel = np.exp(-0.5 * distance**2)
    pooled = np.einsum("ab,wbjk->wajk", kernel, weekly[..., :2])
    rng = np.random.default_rng(5063127)
    weights = rng.multinomial(len(weekly), np.full(len(weekly), 1 / len(weekly)), N_WEEKS)
    draws = np.tensordot(weights, pooled, axes=(1, 0))
    ratios = np.divide(
        draws[..., 0], draws[..., 1], out=np.zeros_like(draws[..., 0]), where=draws[..., 1] > 0
    )
    lower = np.quantile(ratios, QUANTILE, axis=0)
    return descending(lower, pooled[..., 1].sum(0))


def diagnostics(weekly: np.ndarray) -> dict:
    """Withhold consecutive quarter-year blocks, allowing a week of separation."""
    totals = np.zeros((3, HEADS))
    for test in np.array_split(np.arange(len(weekly)), 4):
        train = np.setdiff1d(np.arange(len(weekly)), np.arange(test[0] - 1, test[-1] + 2))
        response = estimate(weekly[train])
        n, d, base = weekly[test].sum(0).transpose(2, 0, 1)
        for i, w in enumerate((0, 1, response)):
            totals[i] += (base + w * (w * d - 2 * n)).sum(0)
    if (totals[0] <= 0).any():
        raise ValueError("Missing validation targets")
    return {
        "full_skill": (1 - totals[1] / totals[0]).tolist(),
        "adjusted_skill": (1 - totals[2] / totals[0]).tolist(),
    }


def fit(models: list[model.Background], cases: Iterable[dict]) -> tuple[np.ndarray, dict]:
    """Only the development year is allowed to affect the response."""
    booked = set()
    stats = {}
    # The archive key identifies the selection day. Its 24 UTC slot is
    # midnight on the next day, so verify against the full scheduled triple.
    eligible = {(int(d), int(t), int(k)) for d, t, k in schedule() if 20250101 <= d < 20260101}
    for case in cases:
        day, issue, h = map(int, (case["day"], case["issue"], case["h"]))
        stamp = datetime.fromtimestamp(issue * 3600, UTC)
        if (
            stamp.year != 2025
            or (day, issue, h) not in eligible
            or day in booked
            or not 1 <= h <= 12
        ):
            raise ValueError("Only distinct 2025 development dates can be calibrated")
        booked.add(day)
        week = stats.setdefault(issue // 168, np.zeros((12, HEADS, 3)))
        for start in range(0, len(case["x"]), 16384):
            batch = slice(start, start + 16384)
            week[h - 1] += terms(case["y"][batch], *model.paired(models, case["x"][batch]))
    if len(stats) < 40:
        raise ValueError("A full development year is required")
    weekly = np.stack([stats[k] for k in sorted(stats)])
    response = estimate(weekly)
    return response, {
        "thresholds": list(THRESHOLDS),
        "importance": IMPORTANCE.tolist(),
        "weeks": len(stats),
        "resamples": N_WEEKS,
        "quantile": QUANTILE,
        "response": response.tolist(),
        **diagnostics(weekly),
    }
