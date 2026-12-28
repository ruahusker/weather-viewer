"""Can earlier forecasts distinguish incoming rain from echoes about to clear?

This module has no observations. Use only earlier forecasts for the wind
comparisons and return a common footprint for the independent scoring step.
"""

from __future__ import annotations

import cv2
import numpy as np

from scripts.fart_storm import physics
from scripts.fart_unified import parcel

SIZE = 128
WIDTHS = (11, 33)
NAMES = ("r29a", "gentle")
KINDS = ("fixed", "upstream", "downstream")
WIND = [physics.FEATURES.index(k) for k in ("steer_u", "steer_v")]
KEYS = NAMES + tuple(f"{k}_{3 * w}_{a}" for w in WIDTHS for k in NAMES for a in KINDS)


def trace(
    wind: np.ndarray, valid: np.ndarray, coordinates: np.ndarray, sign: int
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate backward from the last forecast, in native 6 km coordinates."""
    if (
        wind.ndim != 4
        or wind.shape[0] not in (2, 3)
        or wind.shape[1:] != (parcel.SIZE, parcel.SIZE, 2)
        or valid.shape != wind.shape[1:3]
        or wind.dtype != np.float32
        or valid.dtype != bool
        or sign not in (-1, 1)
        or coordinates.shape[-1] != 2
        or coordinates.ndim != 3
        or coordinates.dtype != np.float32
        or not np.isfinite(wind).all()
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected aligned hourly 6 km winds and a starting grid")
    here = coordinates.copy()
    support = valid.astype("f")
    ok = parcel.sample(support, here) == 1
    factor = sign * 3.6 / (physics.KM * parcel.STEP)
    for hour in range(len(wind) - 1, 0, -1):
        delta = wind[hour - 1] - wind[hour]
        for j in range(parcel.STEP):
            start = wind[hour] + delta * (j / parcel.STEP)
            middle = here + parcel.sample(start, here) * (factor / 2)
            ok &= parcel.sample(support, middle) == 1
            mean = wind[hour] + delta * ((j + 0.5) / parcel.STEP)
            here += factor * parcel.sample(mean, middle)
            ok &= parcel.sample(support, here) == 1
    return here, ok


def positions(
    wind: np.ndarray,
    valid: np.ndarray,
    at: np.ndarray,
    offset: np.ndarray,
    cells: np.ndarray,
) -> tuple:
    """Convert 3 km (row, column) indices to the solver's (column, row) origin."""
    parcel.centers(at, offset)
    if (
        cells.ndim != 1
        or not len(cells)
        or not np.issubdtype(cells.dtype, np.integer)
        or cells.min() < 0
        or cells.max() >= SIZE**2
    ):
        raise ValueError("Expected forecast positions")
    grid = np.stack(np.unravel_index(cells, (SIZE, SIZE))[::-1], -1).astype("f")[
        :, None, :
    ]
    native = (grid + (at - SIZE // 2 - offset)[::-1].astype("f")) / 2
    pts = [grid]
    ok = np.ones(grid.shape[:2], bool)
    for sign in (-1, 1):
        prior, known = trace(wind, valid, native, sign)
        pts.append(grid + (prior - native) * 2)
        ok &= known
    return np.concatenate(pts, 1), ok[:, 0]


def fractions(
    b: np.ndarray, c: np.ndarray, mask: np.ndarray, coords: np.ndarray
) -> tuple:
    """All neighboring pixels must be forecastable, even after interpolation."""
    if (
        mask.dtype != bool
        or mask.shape != (SIZE, SIZE)
        or b.shape != mask.shape
        or c.shape != mask.shape
        or not np.isfinite(b[mask]).all()
        or not np.isfinite(c[mask]).all()
        or coords.ndim != 3
        or coords.shape[1:] != (3, 2)
        or not np.isfinite(coords).all()
        or coords.dtype != np.float32
    ):
        raise ValueError("Unpaired forecast fields")
    x = np.stack((mask, mask & (b >= 20), mask & (c >= 20)), -1).astype("f")
    ok = np.ones(len(coords), bool)
    fields = []
    for w in WIDTHS:
        summed = cv2.boxFilter(
            x, cv2.CV_32F, (w, w), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        result = parcel.sample(summed, coords)
        ok &= (result[..., 0] == w * w).all(1)
        fields.extend(result[..., j] / (w * w) for j in (1, 2))
    return np.concatenate(fields, 1), ok


def forecast(
    b: np.ndarray,
    c: np.ndarray,
    mask: np.ndarray,
    winds: np.ndarray,
    valid: np.ndarray,
    at: np.ndarray,
    offset: np.ndarray,
) -> tuple:
    """Rank only locations where the previous gentle forecast was wet."""
    if (
        b.shape != (2, SIZE, SIZE)
        or c.shape != b.shape
        or mask.dtype != bool
        or mask.shape != b.shape[1:]
        or not np.isfinite(c[:, mask]).all()
        or not np.isfinite(b[:, mask]).all()
    ):
        raise ValueError("Expected a prior and current scene")
    cells = np.flatnonzero(mask & (c[0] >= 20))
    if not len(cells):
        return cells, np.empty(0, bool), np.empty((0, len(KEYS)), "f")
    loc, ok = positions(winds, valid, at, offset, cells)
    z, full = fractions(b[0], c[0], mask, loc)
    scores = np.column_stack((b[1].ravel()[cells], c[1].ravel()[cells], z))
    return cells, ok & full, scores
