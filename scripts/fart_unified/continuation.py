"""Predict survival of an earlier correct 20 dBZ forecast from FART fields only.

Sparsely evaluate at every earlier r29a echo. There are no radar arguments.
The companion training program assigns the conditional target. The result is
a chance under the assumption that the preceding forecast was right.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.special import expit

from scripts.fart_unified import lagged, opportunities

LEVELS = ("initial", "history", "area", "area-rotated")
EXTENDED = ("humidity", "physics", "physics-rotated")
FIT = ("initial", "history", "area")
NATIVE = ("humidity", "physics")
RADII = (11, 33)
FIELDS = ("rh_change",) + tuple(k for k in opportunities.SIGNALS if k != "rh_change")


@dataclass
class Points:
    """Fields on earlier forecasts of rain, indexed by flat position in a scene."""

    lead: int
    lag: int
    cells: np.ndarray
    point: np.ndarray
    region: np.ndarray
    reversed: np.ndarray
    physics: np.ndarray | None = None
    flipped: np.ndarray | None = None

    def x(self, arm: str) -> np.ndarray:
        if arm == "initial":
            return self.point[:, :1]
        if arm == "history":
            return self.point
        fields = [self.point, self.reversed if arm == "area-rotated" else self.region]
        if arm in EXTENDED:
            a = self.flipped if arm == "physics-rotated" else self.physics
            if a is None:
                raise ValueError("Missing native predictors")
            fields.append(a[:, :1] if arm == "humidity" else a)
        elif arm not in LEVELS:
            raise ValueError("Unknown forecast")
        return np.concatenate(fields, -1)


def surrounding(
    before: np.ndarray, current: np.ndarray, second: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Local echo counts over 33 km and 99 km. Do not count uncovered cells as dry."""
    x = np.stack(
        [
            valid,
            (before >= 20) & valid,
            (current >= 20) & valid,
            (second >= 20) & valid,
        ],
        axis=-1,
    ).astype("f")
    fields = []
    for n in RADII:
        y = cv2.boxFilter(
            x, cv2.CV_32F, (n, n), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        fields.append(np.sqrt(y[..., 1:] / y[..., :1].clip(min=1)))
    return np.concatenate(fields, -1)


def native(z: np.ndarray, valid: np.ndarray, r: np.ndarray, c: np.ndarray) -> tuple:
    if (
        z.shape != (32, 32, len(opportunities.SIGNALS))
        or valid.shape != (32, 32)
        or valid.dtype != bool
        or not np.isfinite(z).all()
    ):
        raise ValueError("Bad native columns")
    order = [opportunities.SIGNALS.index(k) for k in FIELDS]
    i, j = r // 4, c // 4
    a = np.where(valid[i, j, None], z[i, j], 0)
    b = np.where((valid[i, j] & valid[31 - i, 31 - j])[:, None], z[31 - i, 31 - j], a)
    return a[:, order], b[:, order]


def features(
    h: int,
    lag: int,
    old: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    valid: np.ndarray,
    weather: tuple | None = None,
) -> Points:
    """Old is oldest first, with only the last one or two forecast hours."""
    if (
        lag not in (1, 2)
        or not 14 <= h <= 60
        or h - lag < 12
        or old.shape != (lag, 128, 128)
        or old.dtype != np.uint8
        or any(w.shape != (128, 128) for w in (valid, b, c))
        or valid.dtype != bool
        or not np.isfinite(b[valid]).all()
        or not np.isfinite(c[valid]).all()
        or np.any((old != lagged.UNKNOWN) & ~valid)
    ):
        raise ValueError("Expected one paired FART scene")
    ok = valid & (old != lagged.UNKNOWN).all(0)
    cells = np.flatnonzero(ok & (old[0] >= 80))
    r, j = np.unravel_index(cells, valid.shape)
    prior = old.astype("f") / 4
    here = [b[r, j], c[r, j], prior[0, r, j]]
    if lag == 2:
        here.append(prior[1, r, j])
    point = np.stack(
        [
            *(np.clip(z, 0, 55) / 20 for z in here),
            np.full(len(cells), (h - 36) / 24, "f"),
        ],
        -1,
    )
    block = surrounding(prior[0], b, c, ok)
    normal = block[r, j]
    rotated = np.where(ok[127 - r, 127 - j, None], block[127 - r, 127 - j], normal)
    extra = (None, None) if weather is None else native(*weather, r, j)
    return Points(h, lag, cells, point, normal, rotated, *extra)


def prediction(x: np.ndarray, fit: dict) -> np.ndarray:
    a = np.asarray(fit["beta"], "d")
    m, s = (np.asarray(fit[k], "d") for k in ("mean", "scale"))
    if (
        x.ndim != 2
        or m.shape != (x.shape[1],)
        or s.shape != m.shape
        or a.shape != (x.shape[1] + 1,)
        or np.any(s <= 0)
        or not all(np.isfinite(v).all() for v in (m, s, a, x))
    ):
        raise ValueError("Wrong fitted model")
    return expit(a[0] + np.clip((x - m) / s, -4, 4) @ a[1:])


def probability(row: Points, fit: dict, arm: str) -> np.ndarray:
    return prediction(row.x(arm), fit[str(row.lag)][arm.removesuffix("-rotated")])
