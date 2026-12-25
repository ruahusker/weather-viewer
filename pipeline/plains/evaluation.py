"""Matched station verification, reliability and weather-block uncertainty.

All diagnostics in this file are retrospective. Nothing here is required by
the network, ingester, or publisher. A block keeps every station and forecast
start in the same week together to avoid treating nearby reports as independent.
"""

from __future__ import annotations

import numpy as np

from .products import union_probability


def average(x: np.ndarray) -> float | None:
    values = x[np.isfinite(x)]
    return round(float(values.mean(dtype=np.float64)), 6) if values.size else None


def reliability(p: np.ndarray, event: np.ndarray) -> list[dict]:
    """Observed event rate in fixed forecast probability bins."""
    good = np.isfinite(p) & np.isfinite(event)
    p, event = p[good], event[good]
    bounds = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0])
    index = np.searchsorted(bounds[1:-1], p, side="right")
    count = np.bincount(index, minlength=len(bounds) - 1)
    predictions = np.bincount(index, weights=p, minlength=len(count))
    actual = np.bincount(index, weights=event, minlength=len(count))
    return [
        {
            "left": float(bounds[i]),
            "right": float(bounds[i + 1]),
            "n": int(n),
            "forecast": round(float(predictions[i] / n), 5),
            "observed": round(float(actual[i] / n), 5),
        }
        for i, n in enumerate(count)
        if n
    ]


def brier(p: np.ndarray, y: np.ndarray, base: np.ndarray, valid: np.ndarray) -> dict:
    """Paired Brier skill with a bootstrap over whole verifying weeks."""
    err = (p - y) ** 2
    ref = (base - y) ** 2
    result = {
        "n": len(p),
        "events": int(y.sum()),
        "observed": round(float(y.mean()), 6),
        "predicted": round(float(p.mean()), 6),
        "brier": round(float(err.mean()), 8),
        "reference": round(float(ref.mean()), 8),
    }
    if ref.sum() > 0:
        result["skill"] = round(float(1 - err.sum() / ref.sum()), 5)
        weeks, idx = np.unique(valid // 168, return_inverse=True)
        scores = np.bincount(idx, weights=err)
        baseline = np.bincount(idx, weights=ref)
        draws = np.random.default_rng(511583).integers(0, len(weeks), (1200, len(weeks)))
        total = baseline[draws].sum(1)
        if total.min() > 0:
            result["interval"] = (
                np.quantile(1 - scores[draws].sum(1) / total, [0.025, 0.975]).round(4).tolist()
            )
    return result


def weekly_uncertainty(
    times: np.ndarray, predicted: np.ndarray, present: np.ndarray, daily: np.ndarray, actual: np.ndarray
) -> dict:
    """Approximate 95% paired intervals under non-overlapping weekly resampling."""
    keep = np.isfinite(predicted) & np.isfinite(present) & np.isfinite(daily) & np.isfinite(actual)
    index, block = np.unique((times - times.min()) // (7 * 24), return_inverse=True)
    if len(index) < 12 or keep.sum() < 100:
        return {}
    # The same draw applies to each field and lead for paired comparisons.
    rng = np.random.default_rng(14079)
    draw = rng.integers(0, len(index), (1200, len(index)))
    count = np.bincount(block, weights=keep.sum(1))
    n = count[draw].sum(1)
    if np.count_nonzero(count) < 10 or not n.min():
        return {}

    def replicate(error: np.ndarray) -> np.ndarray:
        by_week = np.bincount(block, weights=np.where(keep, error, 0.0).sum(1, dtype=np.float64))
        return by_week[draw].sum(1) / n

    def interval(x: np.ndarray) -> list[float]:
        return np.quantile(x, [0.025, 0.975]).round(4).tolist()

    model = replicate(np.abs(predicted - actual))
    fixed = replicate(np.abs(present - actual))
    adjusted = replicate(np.abs(daily - actual))
    return {
        "weeks": len(index),
        "mae": interval(model),
        "improvement_vs_persistence": interval(fixed - model),
        "improvement_vs_daily_cycle": interval(adjusted - model),
    }


def precipitation_window(run: dict, j: int, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Use complete consecutive forecasts only for accumulation verification."""
    if j + 1 < width:
        return None
    selected = slice(j + 1 - width, j + 1)
    if not np.all(np.diff(run["leads"][selected]) == 1):
        return None
    forecast = run["pred"][:, selected]
    actual = run["obs"][:, selected, :, 8]
    return (forecast[..., 10] * forecast[..., 11]).sum(1), actual.sum(1)


def published_six(run: dict, j: int) -> np.ndarray:
    """Apply the exact public union bounds for a complete six-hour window."""
    raw = run["pred"][:, j, :, 17]
    if j < 5 or not np.all(np.diff(run["leads"][j - 5 : j + 1]) == 1):
        return raw
    probs = run["pred"][:, j - 5 : j + 1, :, 10]
    return union_probability(raw, probs, axis=1)


def amount_scores(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Amount, bias and distribution diagnostics on matched complete gauge reports."""
    good = np.isfinite(predicted) & np.isfinite(actual)
    obs, value = actual[good], predicted[good]
    wet = obs >= 0.01
    heavy = obs >= 0.5
    return {
        "n": len(obs),
        "observed": average(obs),
        "predicted": average(value),
        "mae": average(np.abs(value - obs)),
        "wet_count": int(wet.sum()),
        "wet_mae": average(np.abs(value[wet] - obs[wet])),
        "heavy_count": int(heavy.sum()),
        "heavy_bias": average(value[heavy] - obs[heavy]),
    }


def condition_errors(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Show how much smoothing underestimates cold and hot extremes."""
    result = {}
    for key, keep in (("freeze", actual <= 32), ("heat", actual >= 90)):
        selected = keep & np.isfinite(actual) & np.isfinite(predicted)
        e = predicted[selected] - actual[selected]
        result[key] = {"n": len(e), "mae": average(np.abs(e)), "bias": average(e)}
    return result
