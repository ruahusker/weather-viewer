"""Three-hour changes of observed altimeter settings at stationary instruments.

Subtract two readings from the same instrument before any spatial estimate.
This cancels constant offsets and avoids comparing raw local pressure with
mean sea-level pressure. An airport network provides the background and
independent nearby CWOP barometers add bounded local departures.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .archive import catalog
from .cwop import projected, validate
from .records import coordinates

LOG = logging.getLogger(__name__)
LAG = 3
FIELD = "observed_altimeter_change_3h"


def paired(current: np.ndarray, past: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Require unchanged metadata and comparable sample times over the interval."""
    validate(current, t)
    validate(past, t - LAG)
    _, i, j = np.intersect1d(current["site"], past["site"], assume_unique=True, return_indices=True)
    a, b = current[i], past[j]
    dt = a["time"] - b["time"]
    elapsed = LAG * 3600
    use = (
        (np.abs(dt - elapsed) <= 900)
        & (np.abs(a["lat"] - b["lat"]) < 0.0008)
        & (np.abs(a["lon"] - b["lon"]) < 0.0008)
        & (np.abs(a["height"] - b["height"]) <= 1)
        & (a["altimeter"] >= 920)
        & (a["altimeter"] <= 1080)
        & (b["altimeter"] >= 920)
        & (b["altimeter"] <= 1080)
    )
    a, b = a[use], b[use]
    pressure = (a["altimeter"] - b["altimeter"]) * elapsed / dt[use]
    xyz = projected(np.column_stack([a["lon"], a["lat"], a["height"]]))
    valid = np.abs(pressure) <= 14
    xyz, pressure = xyz[valid], pressure[valid]
    _, unique = np.unique(np.floor(xyz[:, :2] * 2).astype(np.int32), axis=0, return_index=True)
    return xyz[unique], pressure[unique].astype(np.float32), a["time"][valid][unique]


@dataclass
class Reference:
    tree: cKDTree
    change: np.ndarray

    @classmethod
    def build(cls, change: np.ndarray, held: np.ndarray | None = None) -> Reference:
        sites = catalog()["surface"]
        usable = np.isfinite(change) & (np.abs(change) <= 14) & [bool(s["asos"]) for s in sites]
        if held is not None:
            usable[held] = False
        if usable.sum() < 100:
            raise ValueError("Insufficient ASOS pressure history")
        xyz = projected(coordinates(sites)[usable])
        return cls(cKDTree(xyz[:, :2]), change[usable].astype(np.float32))

    def estimate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d, idx = self.tree.query(points[:, :2], k=12)
        w = np.exp(-0.5 * (d / 105.0) ** 2) / (d**2 + 10.0**2)
        background = np.sum(w * self.change[idx], axis=1) / w.sum(1).clip(1.0e-14)
        background[d[:, 0] > 200] = np.nan
        return background.astype(np.float32), d[:, 0]


class Barometers:
    def __init__(
        self, reference: Reference, points: np.ndarray, change: np.ndarray, times: np.ndarray
    ) -> None:
        self.reference = reference
        self.times = times
        self.points = points
        if len(points) < 28:
            raise ValueError("Insufficient paired CWOP observations")
        background, _ = reference.estimate(points)
        residual = change - background
        residual[np.abs(residual) > 4] = np.nan
        self.tree = cKDTree(points[:, :2])
        d, idx = self.tree.query(points[:, :2], k=12)
        other = (d > 0.55) & (d < 45)
        peers = np.where(other, residual[idx], np.nan)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
            median = np.nanmedian(peers, axis=1)
        self.valid = (np.isfinite(peers).sum(1) >= 2) & (np.abs(residual - median) < 1.8)
        self.anomaly = np.where(self.valid, residual.clip(-2.5, 2.5), 0)
        self.stats = {
            "pressure": int(self.valid.sum()),
            "pressure_pairs": len(change),
            "pressure_references": len(reference.change),
        }

    def predict(self, query: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        result = np.empty((len(query), 3), np.float32)
        for i in range(0, len(query), 16384):
            s = slice(i, i + 16384)
            q = query[s]
            background, gap = self.reference.estimate(q)
            d, idx = self.tree.query(q[:, :2], k=18)
            w = np.exp(-0.5 * (d / 22.0) ** 2) * np.maximum(0, 1 - (d / 65.0) ** 2) ** 2
            w *= self.valid[idx]
            raw = (w * self.anomaly[idx]).sum(1) / (1.3 + w.sum(1))
            raw[(w > 0.05).sum(1) < 2] = 0
            result[s, 0] = background
            result[s, 1] = raw
            result[s, 2] = 1 - np.exp(-((np.maximum(0.0, gap - 2.3) / 18) ** 2))
        return tuple(result.T)


def asos(current: np.ndarray, past: np.ndarray) -> np.ndarray:
    # Both readings are already in hPa relative to 1000. Column 6 contains
    # mean sea-level pressure and is intentionally excluded.
    result = current[:, 7].astype(np.float32) - past[:, 7].astype(np.float32)
    result[np.abs(result) > 14] = np.nan
    return result
