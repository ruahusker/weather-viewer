"""Local environmental residuals for the Pacific echo distribution.

Use FART's marine-coupled column at or before the requested lead only.
Coordinate conversion is common to the calibration windows and the native
map. A smooth shift of the local event odds cannot seed a clear column.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import pacific_imagery as geo
from . import pacific_transport as tr

VERSION = "pacific-environment-1"
FEATURES = (
    "lower_pressure",
    "fall_three_hour",
    "nearby_low",
    "surface_moisture",
    "moist_925",
    "moist_850",
    "moist_700",
    "wind_850",
    "moistening",
    "shear",
)


def grid(rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project integer FART row and column indices onto the atmospheric lattice."""
    if rows.shape != cols.shape or rows.ndim != 2:
        raise ValueError("Invalid column targets")
    xx = (cols.astype("f") - geo.WEST - tr.OFFSET) / tr.STRIDE
    yy = (rows.astype("f") - geo.NORTH - tr.OFFSET) / tr.STRIDE
    return tuple(tr.sample(a.astype("f"), xx, yy) for a in tr.grid()[2:4])


def predictors(state: np.ndarray, h: int) -> np.ndarray:
    """Column history through lead h, before any radar postprocessing."""
    if state.ndim != 4 or state.shape[1] != 27 or not 1 <= h < len(state):
        raise ValueError("Invalid column history")
    z = state[h].astype("f", copy=False)
    lag = min(h, 3)
    prev = state[h - lag].astype("f", copy=False)

    # NeuralAtmos stores T and Td anomalies with a 10 C difference in
    # reference temperatures at each of these four levels.
    def deficit(a: np.ndarray) -> np.ndarray:
        return np.maximum(a[[1, 7, 12, 17]] - a[[2, 8, 13, 18]] + 10, 0)

    d = deficit(z)
    trend = (deficit(prev)[1:].mean(0) - d[1:].mean(0)) / lag
    p = z[0]
    # In the 21 km column, a 23-cell window reaches roughly 230 km out.
    local = cv2.erode(cv2.GaussianBlur(p, (0, 0), 1.5), np.ones((23, 23), "u1"))
    nearby = cv2.GaussianBlur(local, (0, 0), 3)
    result = np.stack(
        [
            -p / 10,
            (prev[0] - p) / lag,
            -nearby / 10,
            (4 - d[0]) / 4,
            (5 - d[1]) / 5,
            (7 - d[2]) / 7,
            (9 - d[3]) / 9,
            (np.hypot(z[14], z[15]) - 10) / 10,
            trend,
            (np.hypot(z[19] - z[9], z[20] - z[10]) - 10) / 10,
        ]
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite atmospheric predictor")
    return result.clip(-3, 3)


def coefficients(values: tuple) -> np.ndarray:
    w = np.asarray(values, "f")
    if w.shape != (2, len(FEATURES)) or not np.isfinite(w).all() or np.abs(w).max() > 2:
        raise ValueError("Invalid environmental calibration")
    return w


def adjust(
    raw: np.ndarray, state: np.ndarray, h: int, xy: tuple, weights: tuple
) -> np.ndarray:
    """Separate offsets for coverage and core intensity, bounded in log odds."""
    w = coefficients(weights)
    offset = np.einsum("cyx,kc->kyx", predictors(state, h), w)
    sample = tr.sample(offset, *xy)
    view = np.moveaxis(raw, -3, 0)
    if view.shape[0] != 4 or sample[0].size != view[0].size:
        raise ValueError("Invalid placement lattice")
    multiplier = np.exp(-sample.clip(-1.2, 1.2)).reshape(2, *view.shape[1:])
    den = view + (1 - view) * multiplier.repeat(2, axis=0)
    return np.minimum.accumulate(raw / np.moveaxis(den, 0, -3), axis=-3)
