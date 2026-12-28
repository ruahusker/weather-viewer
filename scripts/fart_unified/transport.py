"""Move earlier forecast echoes in the same launch using FART's 700–500 hPa flow.

All coordinates are in the extended native 3 km grid. Use true east and north
winds with the local projection. Integrate backward in four steps per hour.
Lost support stays unknown at the outside edge and below high terrain.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from scripts.fart_unified import features as f
from scripts.fart_unified.lagged import UNKNOWN

NATIVE = 128
STEP = 4
VALID = f.WX.index("valid")
LAYERS = (("above700", "u700", "v700"), ("above500", "u500", "v500"))
HOURS = (1, 2)
CHANNELS = ("known", "weak", "wet", "intense", "mean", "maximum", "heavy")
N = len(CHANNELS)


@lru_cache(maxsize=1)
def origin() -> np.ndarray:
    pos = np.stack(np.meshgrid(*[np.arange(NATIVE, dtype="f")] * 2), -1)
    pos.flags.writeable = False
    return pos


def steering(x: np.ndarray, projection: np.ndarray) -> tuple:
    if (
        x.shape[:2] != (32, 32)
        or x.shape[2] < len(f.WX)
        or projection.shape != (32, 32, 4)
    ):
        raise ValueError("Unaligned winds")
    flow = np.zeros((32, 32, 2), "f")
    mass = np.zeros((32, 32), "f")
    for mask, u, v in LAYERS:
        ids = [f.WX.index(u), f.WX.index(v)]
        velocity = x[..., ids].astype("f") * f.SCALE[ids] + f.SHIFT[ids]
        ok = (x[..., VALID] > 0.5) & (x[..., f.WX.index(mask)] > 0.5)
        flow += np.where(ok[..., None], velocity, 0.0)
        mass += ok
    a, b = np.moveaxis(flow / mass.clip(min=1)[..., None], -1, 0)
    velocity = a[..., None] * projection[..., :2] + b[..., None] * projection[..., 2:]
    if not np.isfinite(velocity).all():
        raise ValueError("Missing forecast vector")
    return velocity.astype("f"), mass > 0


def wind(x: np.ndarray, site: str) -> tuple:
    """Interpolate at the actual positions 2, 6, ..., 126 on the native grid."""
    vel, ok = steering(x, f.tile(site).projection)

    def upscale(a: np.ndarray) -> np.ndarray:
        return cv2.remap(
            a,
            (origin() - f.OFFSET) / f.STEP,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    mass = upscale(ok.astype("f"))
    return upscale(vel) / mass.clip(min=0.2)[..., None], mass >= 0.5


def departure(v: np.ndarray, valid: np.ndarray, reverse: bool = False) -> np.ndarray:
    if (
        v.shape != (NATIVE, NATIVE, 2)
        or valid.shape != v.shape[:2]
        or valid.dtype != bool
        or not np.isfinite(v).all()
    ):
        raise ValueError("Bad motion grid")
    vel = v.astype("f") * ((1.0 if reverse else -1.0) / STEP)
    loc = origin().copy()
    alive = valid.copy()
    coords = []
    for i in range(2 * STEP):
        dx = cv2.remap(vel, loc, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        loc += dx
        alive &= (
            (loc[..., 0] >= 0)
            & (loc[..., 0] <= 127)
            & (loc[..., 1] >= 0)
            & (loc[..., 1] <= 127)
        )
        alive &= cv2.remap(valid.astype("u1"), loc, None, cv2.INTER_NEAREST) > 0
        if (i + 1) % STEP == 0:
            coords.append(np.where(alive[..., None], loc, -2.0))
    return np.stack(coords).astype("f")


def warp(prior: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Chronological input [-2,-1]. Return nearest first [-1,-2] with no echo blending."""
    if (
        prior.shape != (2, 128, 128)
        or prior.dtype != np.uint8
        or points.shape != (2, 128, 128, 2)
        or points.dtype != np.float32
        or not np.isfinite(points).all()
    ):
        raise ValueError("Two prior frames required")
    return np.stack(
        [
            cv2.remap(
                frame,
                p,
                None,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=UNKNOWN,
            )
            for frame, p in zip(prior[::-1], points, strict=True)
        ]
    )


def ordered(prior: np.ndarray, x: np.ndarray, s: np.ndarray, mode: str) -> np.ndarray:
    if (
        mode not in ("static", "advect", "reverse", "none")
        or prior.shape != (len(s), 2, 128, 128)
        or len(prior) != len(x)
        or prior.dtype != np.uint8
    ):
        raise ValueError("Previous forecast alignment")
    if mode == "static":
        return prior[:, ::-1].copy()
    if mode == "none":
        return np.full_like(prior, UNKNOWN)
    return np.stack(
        [
            warp(z, departure(*wind(a, str(name)), mode == "reverse"))
            for z, a, name in zip(prior, x, s, strict=True)
        ]
    )


def pool(z: np.ndarray) -> np.ndarray:
    """Count eligible 3 km cells in each 12 km block without an observation mask."""
    if z.shape[-2:] != (128, 128):
        raise ValueError("Need native fields")
    return z.reshape(*z.shape[:-2], 32, 4, 32, 4).sum((-1, -3), dtype="f")


def summary(z: np.ndarray) -> np.ndarray:
    """Encode two earlier forecasts, retaining availability and the unrounded wet count."""
    if z.ndim != 4 or z.shape[1:] != (2, NATIVE, NATIVE) or z.dtype != np.uint8:
        raise ValueError("Earlier echo codes required")
    known = z != UNKNOWN
    code = np.where(known, z, 0)
    n = pool(known)
    rates = [pool(code >= k * 4) / n.clip(min=1) for k in (5, 20, 35)]
    intensity = code.astype("f") / 120.0
    peak = intensity.reshape(len(z), 2, 32, 4, 32, 4).max((-1, -3))
    channels = [
        n / 16,
        *rates,
        pool(intensity) / n.clip(min=1),
        peak,
        pool(np.maximum(intensity - 2 / 3, 0)) / n.clip(min=1),
    ]
    return (
        np.stack(channels, -1)
        .transpose(0, 2, 3, 1, 4)
        .reshape(len(z), 32, 32, 2 * N)
        .astype("f2")
    )


def counts(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Conditional count pairs in wet and dry prior areas for each lag.

    Endpoint state uses 0 for unknown, 1 for clear and 2 for wet. Input
    forecast strength has a separate encoding of 0.25 dBZ and 255 unknown.
    """
    if (
        y.ndim != 3
        or y.shape[1:] != (128, 128)
        or z.shape != (len(y), 2, 128, 128)
        or y.dtype != np.uint8
        or z.dtype != np.uint8
        or np.any(y > 2)
    ):
        raise ValueError("Bad echo states")
    pairs = []
    for lag in range(2):
        for cond in (z[:, lag] < 80, (z[:, lag] >= 80) & (z[:, lag] != UNKNOWN)):
            pairs.extend([pool(cond & (y > 0)), pool(cond & (y == 2))])
    return np.stack(pairs, -1).astype("u1")
