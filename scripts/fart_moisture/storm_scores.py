"""Score forecast-only variants on identical two-hour radar footprints."""

from __future__ import annotations

import numpy as np

from scripts.fart_moisture import metrics, sequence_common


def compare(
    before: np.ndarray, after: np.ndarray, obs: np.ndarray, base: int = 0
) -> np.ndarray:
    """Compare each challenger to the baseline on the same preceding hits."""
    if not 0 <= base < len(before):
        raise ValueError("Bad comparison index")
    pick = [*range(len(before)), base]
    counts = sequence_common.compare(before[pick], after[pick], obs[0], obs[1], 20.0)
    return counts[..., [0, 2, 1]]


def results(rows: list, obs: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    if (
        first.shape != second.shape
        or first.ndim != 3
        or len(first) < 4
        or obs.shape != (2, *first.shape[1:])
        or len(rows) != 2
    ):
        raise ValueError("Expected two co-located radar and forecast hours")
    if not np.isfinite(obs).any(axis=(-2, -1)).all():
        raise ValueError("Missing reference")
    common = np.isfinite(obs).all(axis=0)
    match = metrics.Match(np.where(common, obs[1], np.nan), second[0])
    control = compare(first, second, obs)
    extra = compare(first, second, obs, 3)
    # Transition CSI uses all cells covered by both scans. In contrast,
    # common and prior above require a correct initial forecast.
    active0 = (first >= 20.0) & common
    active1 = (second >= 20.0) & common
    measured = (obs >= 20.0) & common
    ground = np.stack([(~measured[0] & measured[1]), (measured[0] & ~measured[1])])
    maps = np.stack([~active0 & active1, active0 & ~active1])
    yx = ground[:, None] & maps

    def count(q: np.ndarray) -> np.ndarray:
        return np.count_nonzero(q, axis=(-2, -1))

    truth = np.broadcast_to(count(ground[:, None]), maps.shape[:2])
    timing = np.stack([truth, count(maps), count(yx)], axis=-1)
    return {
        "site": rows[1]["name"],
        "valid": rows[1]["valid"],
        "leads": rows[1]["lead"],
        "common": control,
        "prior": extra,
        "transition": timing.transpose(1, 0, 2),
        "scores": np.stack([match.score(y) for y in second]),
        "static": np.stack([match.score(y)[1] for y in first]),
        "wet": count(active0),
        "carry": count(active0 & active1),
        "reference": np.array([count(measured[0]), count(measured[0] & measured[1])]),
    }
