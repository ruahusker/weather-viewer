"""Locate stronger simulated returns using observed cloud contrast and cooling."""

from __future__ import annotations

import numpy as np

from .echo_environment import AIR, CHANNELS, SKY
from .storm_model import map_intensity


def cloud_rank(x: np.ndarray) -> np.ndarray:
    """A low exceedance quantile at colder, growing parts of a cloud shield.

    Use measured structure along the estimated track, without drawing random
    texture or repeating a radar site's last valid gates. Retain a stationary
    contribution where the source moves out of the satellite sector.
    """
    if x.shape != (len(x), CHANNELS):
        raise ValueError("Unknown cloud features")
    views = x[:, AIR:].astype("f", copy=False).reshape(-1, 2, SKY)
    _ir, wv, _, local, anomaly, spread, _, broad, vapour, _, cooling = (
        views[:, :, k] for k in range(11)
    )
    sigma = np.maximum(0, 6 * spread)
    signal = (
        -6 * anomaly / (sigma + 0.65)
        + 0.42 * 25 * (broad - local) / (sigma + 4)
        + 0.16 * 15 * (vapour - wv) / (3 + 0.45 * sigma)
        + 0.22 * np.clip(cooling, -2, 2)
    )
    known = views[..., -1]
    tracked = (0.87 - 0.19 * x[:, AIR - 2].astype("f")) * known[:, 1]
    local_weight = (1 - tracked) * known[:, 0]
    index = signal[:, 0] * local_weight + signal[:, 1] * tracked
    return 0.035 + 0.93 / (1 + np.exp(np.clip(1.9 * index, -9, 9)))


def ordered(p: np.ndarray, rank: np.ndarray, amount: float) -> np.ndarray:
    """Rank locations using conditional odds and the observed cloud structure.

    The original probabilities are retained for verification. Only the
    deterministic echo display uses this ranking. Each strength needs its
    own calibration before evaluating or issuing a forecast.
    """
    if not 0 <= amount <= 4 or rank.shape != (len(p),) or not np.all((rank > 0) & (rank < 1)):
        raise ValueError("Invalid echo detail configuration")
    if not amount:
        return p
    factor = np.exp((2 * amount) * (rank.astype("f") - 0.5))[:, None, None]
    return p / (p + np.maximum(1 - p, 0) * factor)


def intensity(p: np.ndarray, cuts: np.ndarray, rank: np.ndarray, amount: float) -> np.ndarray:
    return map_intensity(ordered(p, rank, amount), cuts)


def neighborhood(rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Three-cell reference using only valid neighbors, including clear air."""
    import cv2

    y = rows.astype("i4") - int(rows.min())
    x = cols.astype("i4") - int(cols.min())
    grid = np.zeros((int(y.max()) + 1, int(x.max()) + 1, 4), np.float32)
    grid[y, x, 3] = 1
    grid[y, x, :3] = np.maximum(0, values)
    avg = cv2.blur(grid, (3, 3), borderType=cv2.BORDER_CONSTANT)[y, x]
    return avg[:, :3] / np.maximum(0.1, avg[:, 3:])


def smooth(values: np.ndarray, mean: np.ndarray, weight: float) -> np.ndarray:
    """Weak, isolated background samples have less support than a resolved echo."""
    if not 0 <= weight <= 1:
        raise ValueError("Invalid neighborhood weight")
    v = (1 - weight) * np.maximum(values, 0) + weight * mean
    return np.around(np.where(v >= 5, v, -32), 2)
