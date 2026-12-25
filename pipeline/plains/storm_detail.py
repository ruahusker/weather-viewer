"""Carry measured fine structure with storm motion as the forecast envelope evolves.

The neural distribution smooths uncertainty in position across neighboring
cells. A single backward trajectory locates the initial sample at native
precision. The difference between that sample and its radar neighborhood
supplies spatial structure. No background noise, later radar, or artificial
storm cores are inserted. A coverage hole never becomes observed clear sky.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .storm_features import ECHO_KEYS, STEPS, STORM_LEADS


@dataclass(frozen=True)
class Recipe:
    """Motion influence on the local mean and departures, indexed by lead."""

    mean: tuple[float, ...]
    fine: tuple[float, ...]
    window: int = 11
    divergence: float = 14

    def __post_init__(self) -> None:
        if (
            len(self.mean) != len(STORM_LEADS)
            or len(self.fine) != len(STORM_LEADS)
            or not 3 <= self.window <= 35
            or not self.window % 2
            or not 6 <= self.divergence <= 40
            or any(
                not 0 <= a <= b <= 1 for a, b in zip(self.mean, self.fine, strict=True)
            )
        ):
            raise ValueError("Invalid radar detail settings")

    def record(self) -> dict:
        """Include the method in the release pin, independently of the weights."""
        return {"method": "tracked-anomalies-v1", **asdict(self)}

    @classmethod
    def load(cls, detail: dict) -> Recipe:
        if (
            detail.get("method") != "tracked-anomalies-v1"
            or type(detail.get("window")) is not int
        ):
            raise ValueError("Unknown echo detail method")
        return cls(
            tuple(float(x) for x in detail["mean"]),
            tuple(float(x) for x in detail["fine"]),
            detail["window"],
            float(detail["divergence"]),
        )

    def apply(
        self,
        y: np.ndarray,
        x: np.ndarray,
        delta: np.ndarray,
        h: int,
        initial: np.ndarray,
        motion: np.ndarray,
        field: np.ndarray,
    ) -> np.ndarray:
        """Use the exact same forecast path in historical tests and production."""
        advected, mean = transport(y, x, delta, h, initial, motion, self.window)
        return combine(field, advected, mean, h, self)


def transport(
    y: np.ndarray,
    x: np.ndarray,
    delta: np.ndarray,
    h: int,
    initial: np.ndarray,
    motion: np.ndarray,
    window: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate one observed cell and its valid-area mean on a measured trajectory."""
    size = len(y)
    if (
        h not in STORM_LEADS
        or not size
        or y.shape != (size,)
        or x.shape != (size,)
        or initial.shape != (size, len(ECHO_KEYS))
        or motion.shape != initial.shape
        or delta.shape != (size, 2)
        or not np.isfinite(delta).all()
        or not 3 <= window <= 35
        or not window % 2
    ):
        raise ValueError("Mismatched radar observations or track")
    rows = y.astype(np.int32) - int(y.min())
    cols = x.astype(np.int32) - int(x.min())
    height, width = int(rows.max()) + 1, int(cols.max()) + 1
    # Use exactly the same sub-pixel displacement precision in replays and live.
    dx, dy = (delta.astype("f2").astype("f") * (h * STEPS)).T
    iy = rows + np.rint(dy).astype(np.int32)
    ix = cols + np.rint(dx).astype(np.int32)
    inside = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
    iy.clip(0, height - 1, out=iy)
    ix.clip(0, width - 1, out=ix)
    points = np.full((height, width), -1, np.int32)
    points[rows, cols] = np.arange(size, dtype=np.int32)
    lookup = points[iy, ix]
    inside &= lookup >= 0
    sampled = initial[lookup].astype(np.float32, copy=False)
    measured = inside[:, None] & np.isfinite(sampled) & np.isfinite(motion)
    # A displaced source may lie beyond the footprint. Do not manufacture
    # detail there, even when a valid launch exists at the destination.
    advected = np.where(measured, np.maximum(sampled, 0), np.nan)
    mean = np.full_like(advected, np.nan)
    buf = np.zeros((height, width), dtype=np.float32)

    def local(values: np.ndarray) -> np.ndarray:
        buf[rows, cols] = values
        field = cv2.blur(buf, (window, window), borderType=cv2.BORDER_CONSTANT)
        return field[rows, cols]

    for j in range(len(ECHO_KEYS)):
        mask = measured[:, j]
        weight = local(mask)
        total = local(np.where(mask, advected[:, j], 0))
        good = mask & (weight >= 0.2)
        np.divide(total, weight, where=good, out=mean[:, j])
    return advected, mean


def combine(
    predicted: np.ndarray,
    advected: np.ndarray,
    mean: np.ndarray,
    h: int,
    recipe: Recipe,
) -> np.ndarray:
    """Preserve the measured small scales while allowing growth and dissipation."""
    if (
        h not in STORM_LEADS
        or predicted.ndim != 2
        or predicted.shape[1] != len(ECHO_KEYS)
        or predicted.shape != advected.shape
        or mean.shape != predicted.shape
    ):
        raise ValueError("Inconsistent radar detail fields")
    a, b = recipe.mean[h - 1], recipe.fine[h - 1]
    out = predicted.copy()
    if not b:
        return out
    for k in range(len(ECHO_KEYS)):
        used = (
            np.isfinite(predicted[:, k])
            & np.isfinite(advected[:, k])
            & np.isfinite(mean[:, k])
        )
        target = np.maximum(predicted[used, k], 0)
        source = advected[used, k]
        local = mean[used, k]
        # Average over an area in dBZ only to separate spatial scales. This
        # is an intensity forecast, never a rainfall or linear-Z integration.
        change = a * (local - target) + b * (source - local)
        # A forecast far from the local radar background is evidence for
        # formation or decay. Fade the transported structure in those cells.
        disagreement = np.abs(target - local)
        support = (1 - (disagreement - 5) / recipe.divergence).clip(0, 1)
        support = support**2 * (3 - 2 * support)
        mixed = (target + change * support).clip(0, 75)
        # No extrapolation above both the observed and predicted peak.
        mixed = np.minimum(mixed, np.maximum(source, target))
        out[used, k] = np.where(mixed >= 5, mixed, -32)
    ok = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
    out[ok, 1] = np.minimum(out[ok, 1], out[ok, 0])
    np.rint(out * 100, out=out)
    return out / 100
