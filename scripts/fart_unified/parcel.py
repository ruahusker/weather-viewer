"""Track relative humidity through two hours of FART's own 6 km atmosphere.

Directions are grid-relative. The 6 km archive carries column and row winds
in metres per second. Nothing here uses a matched radar footprint.
"""

from __future__ import annotations

import cv2
import numpy as np

from scripts.fart_storm import physics

STEP = 4
SIZE = physics.SIZE
LAYERS = ("low", "mid", "deep")
MOTION = ("current", "fixed", "along", "opposite")
OTHER = ("net_condensation", "moisture_convergence", "cloud")
NAMES = tuple(k + "_" + m for k in LAYERS for m in MOTION) + OTHER
WIND = ("low_u", "low_v", "steer_u", "steer_v")
SOURCE = (
    *WIND,
    "low_rh",
    "mid_rh",
    "condensed",
    "evaporated",
    "low_moisture_convergence",
    "cloud",
)
INDEX = [physics.FEATURES.index(k) for k in SOURCE]


def centers(at: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Network points 2, 6, ..., 126 in the site's 3 km scene."""
    if (
        at.shape != (2,)
        or offset.shape != (2,)
        or not np.array_equal(offset, at // 2 * 2 + 1 - SIZE)
    ):
        raise ValueError("Unregistered native origin")
    y, x = (at[:, None] - 64 + 2 + 4 * np.arange(32) - offset[:, None]) / 2
    return np.stack(np.meshgrid(x, y), -1).astype("f")


def sample(field: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return cv2.remap(field, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def trace(
    wind: np.ndarray, valid: np.ndarray, pos: np.ndarray, direction: int
) -> tuple:
    """Midpoint integration with linear time interpolation of three wind grids."""
    if (
        wind.shape != (3, SIZE, SIZE, 2)
        or not np.isfinite(wind).all()
        or valid.dtype != bool
        or valid.shape != (SIZE, SIZE)
        or not np.isfinite(pos).all()
        or pos.shape != (32, 32, 2)
        or pos.dtype != np.float32
        or direction not in (-1, 1)
    ):
        raise ValueError("Invalid transport")
    support = valid.astype("f")
    here = pos.copy()
    ok = sample(support, here) == 1
    factor = direction * 3.6 / (physics.KM * STEP)
    w = wind.astype("f", copy=False)
    for hour in (2, 1):
        difference = w[hour - 1] - w[hour]
        for j in range(STEP):
            start = w[hour] + (j / STEP) * difference
            half = here + sample(start, here) * (factor / 2)
            ok &= sample(support, half) == 1
            mid = w[hour] + ((j + 0.5) / STEP) * difference
            here += factor * sample(mid, half)
            ok &= sample(support, here) == 1
    return here, ok


def fields(x: np.ndarray, valid: np.ndarray, pos: np.ndarray) -> tuple:
    """Return both layer changes and the lower of the two humidities."""
    if x.shape != (3, SIZE, SIZE, len(SOURCE)) or not np.isfinite(x).all():
        raise ValueError("Three consecutive native fields required")
    x = x.astype("f", copy=False)
    humidity = x[..., 4:6]
    if humidity.min() < 0 or humidity.max() > 1.501:
        raise ValueError("Bad humidity unit")
    current = sample(humidity[2], pos)
    earlier = sample(humidity[0], pos)
    ok = sample(valid.astype("f"), pos) == 1
    previous = [earlier]
    for sign in (-1, 1):
        levels = []
        for i in (0, 1):
            old, known = trace(x[..., 2 * i : 2 * i + 2], valid, pos, sign)
            ok &= known
            levels.append(sample(humidity[0, ..., i], old))
        previous.append(np.stack(levels, -1))

    def levels_with_deep(a: np.ndarray) -> np.ndarray:
        return np.concatenate((a, np.min(a, axis=-1, keepdims=True)), -1)

    now = levels_with_deep(current)
    changes = [now - levels_with_deep(v) for v in previous]
    parts = np.stack([now, *changes], -1).reshape(32, 32, -1)
    q = sample(x[2, ..., 6:], pos)
    features = np.concatenate((parts, (q[..., 0:1] - q[..., 1:2]), q[..., 2:]), -1)
    return np.where(ok[..., None], features, 0), ok


def sequence(
    values: np.ndarray, valid: np.ndarray, at: np.ndarray, offset: np.ndarray
) -> tuple:
    if values.shape != (5, SIZE, SIZE, len(physics.FEATURES)):
        raise ValueError("Need two previous and three current forecast hours")
    pos = centers(at, offset)
    v = values[..., INDEX].astype("f")
    examples = [fields(v[i : i + 3], valid, pos) for i in range(3)]
    return tuple(np.stack(a) for a in zip(*examples, strict=True))
