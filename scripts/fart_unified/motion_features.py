"""Native temporal inputs and 12 km advection for three-hour path prediction.

All three reflectivities are forecasts from the same earlier FART issue.
The trajectory is stepped in native 3 km pixel coordinates using the projected
700–500 hPa velocity at the target lead. No correcting radar enters this file.
"""

from __future__ import annotations

import cv2
import numpy as np

from scripts.fart_unified import features, lagged, transport

ARMS = ("still", "wind", "spread")
SPEEDS = (0.5, 1.0, 1.5)
WEIGHTS = (0.25, 0.5, 0.25)
SIDE = 32
BLOCK = 4
P = 4
LOCAL = 3 * P
MOVING = 2 * P
TOTAL = LOCAL + 2 * MOVING
ORIGIN = np.stack(np.meshgrid(*[np.arange(SIDE, dtype="f")] * 2), -1)
ORIGIN.flags.writeable = False


def summary(x: np.ndarray) -> np.ndarray:
    """Fractions represented on the 4x4 subgrid, preserving missing state."""
    if (
        x.shape != (3, 128, 128)
        or x.dtype != np.uint8
        or np.any((x > 0) & (x < 20))
        or not np.array_equal(
            x == lagged.UNKNOWN, np.broadcast_to(x[:1] == lagged.UNKNOWN, x.shape)
        )
    ):
        raise ValueError("Expected three quarter-dBZ FART maps on the same geography")
    valid = x != lagged.UNKNOWN
    strength = np.where(valid, x.clip(max=180), 0).astype("f") / 180
    z = np.stack([valid, (x >= 20) & valid, (x >= 80) & valid, strength], -1).astype(
        "f"
    )
    return z.reshape(3, SIDE, BLOCK, SIDE, BLOCK, P).mean((2, 4))


def trajectories(v: np.ndarray, valid: np.ndarray, reverse: bool = False) -> tuple:
    """Trace 4x4 block centers, preserving offset from pressure sample locations."""
    if (
        v.shape != (SIDE, SIDE, 2)
        or valid.shape != v.shape[:-1]
        or valid.dtype != bool
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or np.any(v[~valid] != 0)
    ):
        raise ValueError("Wind and validity must be complete and aligned")
    speeds = np.array(SPEEDS, dtype="f")[:, None, None, None]
    delta = (1 if reverse else -1) * speeds / (BLOCK * transport.STEP)
    # Pressure grid is at 2,6,... but the average of 0..3 is at 1.5.
    shift = ((BLOCK - 1) * 0.5 - features.OFFSET) / BLOCK
    loc = np.broadcast_to(ORIGIN, (len(SPEEDS), SIDE, SIDE, 2)).copy()
    alive = np.ones(loc.shape[:-1], bool)
    winds = np.concatenate((v, valid[..., None].astype("f")), -1)
    positions = []
    for step in range(2 * transport.STEP):
        a = cv2.remap(
            winds,
            (loc + shift).reshape(-1, SIDE, 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(*alive.shape, 3)
        alive &= a[..., 2] >= 0.5
        loc += delta * a[..., :2] / np.maximum(a[..., 2:], 0.5)
        alive &= np.all((loc >= 0) & (loc <= SIDE - 1), axis=-1)
        if (step + 1) % transport.STEP == 0:
            positions.append(np.where(alive[..., None], loc, -2.0).astype("f"))
    return tuple(positions)


def incoming(z: np.ndarray, paths: tuple) -> tuple:
    if (
        z.shape != (3, SIDE, SIDE, P)
        or len(paths) != 2
        or any(a.shape != (len(SPEEDS), SIDE, SIDE, 2) for a in paths)
    ):
        raise ValueError("Invalid speed or lag fields")
    parts = []
    for prev, pos in zip(z[:2], reversed(paths), strict=True):
        a = cv2.remap(
            prev,
            pos.reshape(-1, SIDE, 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        parts.append(a.reshape(len(SPEEDS), SIDE, SIDE, P))
    values = np.concatenate(parts, -1)
    return values[1], (values * np.array(WEIGHTS, dtype="f")[:, None, None, None]).sum(
        0
    )


def scene(
    x: np.ndarray, v: np.ndarray, valid: np.ndarray, reverse: bool = False
) -> np.ndarray:
    z = summary(x)
    # Even in clear scenes, outside trajectories are unknown.
    wind, spread = incoming(z, trajectories(v, valid, reverse))
    return np.concatenate([*z, wind, spread], -1).transpose(2, 0, 1).astype("f2")


def pack(
    x: np.ndarray, v: np.ndarray, valid: np.ndarray, reverse: bool = False
) -> np.ndarray:
    if not len(x) or len(v) != len(x) or len(valid) != len(x):
        raise ValueError("Unpaired pressure archive")
    result = np.empty((len(x), TOTAL, SIDE, SIDE), "f2")
    for i, fields in enumerate(zip(x, v, valid, strict=True)):
        result[i] = scene(*fields, reverse)
    return result
