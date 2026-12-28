"""Measure where observed and forecast echoes fall, with no model fitting.

Signs describe the error, forecast minus observation. A positive hour means
the later forecast frame aligned with the fixed observation (forecast late).
An east error samples east of the measurement. No cyclic or padded matches.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.fart_moisture.environment import axes, geometry
from scripts.fart_moisture.metrics import box

STEP = 3
CUTS = (5, 20, 35)
KM = (0, 15, 33, 60, 90, 120)
DISTANCE = ("exact", "1_15", "16_33", "34_60", "61_90", "91_120", "over120", "absent")
REGIONS = ("blocked", "taper_capped", "taper_open", "full")
SCORES = ("measured", "observed", "forecast", "hit", "cross", "energy")
POSITIONS = tuple(
    sorted(
        (
            (x, y)
            for x in range(-60, 61, 15)
            for y in range(-60, 61, 15)
            if x * x + y * y <= 60**2
        ),
        key=lambda pair: (pair[0] ** 2 + pair[1] ** 2, pair),
    )
)
MATCHES = (
    "observed",
    "forecast",
    "paired",
    "east",
    "north",
    "km",
    "interior",
    "inner_east",
    "inner_north",
    "inner_km",
)


@lru_cache(maxsize=128)
def projection(at: tuple[int, int]) -> np.ndarray:
    """Map local east/north km into column/row pixels at the patch center."""
    g = geometry(axes(at, 3, 1), np.ones((3, 3), bool))
    # Geometry uses vectors restricted to the supplied domain.
    a, b, c, d = [
        v.ravel()[4] for v in (g.col_east, g.row_east, g.col_north, g.row_north)
    ]
    matrix = 1000.0 * np.array([[a, c], [b, d]], dtype=float)
    if not 0.10 < -np.linalg.det(matrix) < 0.12:
        raise ValueError("Unexpected projection or scale")
    matrix.flags.writeable = False
    return matrix


def counts(
    observed: np.ndarray, predicted: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Contingency counts and paired FSS terms with the historical 90% rule."""
    if (
        observed.shape != valid.shape
        or predicted.shape != valid.shape
        or valid.dtype != bool
    ):
        raise ValueError("Inconsistent observation mask")
    a = valid & observed
    b = valid & predicted
    n = np.count_nonzero(a)
    m = np.count_nonzero(b)
    cross = energy = 0.0
    if n or m:
        cover = box(valid, 11)
        centers = valid & (cover >= 109)
        weights = cover[centers].astype("d")
        u = box(a, 11)[centers] / weights
        v = box(b, 11)[centers] / weights
        cross = 2 * (u * v).sum()
        energy = (u * u + v * v).sum()
    return np.array([valid.sum(), n, m, (a & b).sum(), cross, energy])


def bins(predicted: np.ndarray, observed: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Count measured wet targets by dry mask class and nearest forecast echo.

    Use the *whole* forecast tile, including cells beyond the measured area.
    Distances here are nominal equal-area grid km. No prediction anywhere on
    the tile is its own bin, never a 0 km target. Input masks already exclude
    any invalid locations.
    """
    if predicted.shape != observed.shape or zone.shape != observed.shape:
        raise ValueError("Mismatched event grids")
    if not observed.any():
        return np.zeros((len(REGIONS), len(DISTANCE)), "i4")
    z = zone[observed]
    if z.min() < 0 or z.max() >= len(REGIONS):
        raise ValueError("Unknown region")
    if predicted.any():
        d = cv2.distanceTransform(
            (~predicted).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        b = np.searchsorted(KM, d[observed] * STEP, side="left")
    else:
        b = np.full(z.shape, len(DISTANCE) - 1)
    flat = z.astype("i4") * len(DISTANCE) + b
    return (
        np.bincount(flat, minlength=len(DISTANCE) * len(REGIONS))
        .reshape(len(REGIONS), len(DISTANCE))
        .astype("i4")
    )


def regions(support: np.ndarray, ceiling: np.ndarray) -> np.ndarray:
    """Which points can reach 20 dBZ in r29a, before the area filter?"""
    if (
        not np.isfinite(support).all()
        or not np.isfinite(ceiling).all()
        or support.min() < 0
        or support.max() > 1
        or ceiling.shape != support.shape
    ):
        raise ValueError("Invalid forecast support")
    return np.select(
        [support <= 0, ceiling < 20, support < 1], [0, 1, 2], default=3
    ).astype("u1")


@dataclass(frozen=True)
class Shift:
    """Index complete observed boxes and all candidate forecast windows once."""

    target: np.ndarray
    source: np.ndarray
    raster: tuple[int, int]

    @classmethod
    def make(cls, valid: np.ndarray, mask: np.ndarray, matrix: np.ndarray) -> Shift:
        if (
            valid.shape != mask.shape
            or valid.ndim != 2
            or valid.dtype != bool
            or mask.dtype != bool
            or np.any(valid & ~mask)
        ):
            raise ValueError("Observation outside forecast tile")
        offsets = np.rint(np.asarray(POSITIONS) @ matrix.T).astype("i4")
        if len(np.unique(offsets, axis=0)) != len(offsets):
            raise ValueError("Nonunique offsets")
        x, y = offsets.T
        height, width = valid.shape
        border = np.array([max(abs(x)), max(abs(y))])
        # An interior rectangle with room for every candidate and half a box.
        ok = box(valid, 11) == 121
        c, r = border + 5
        ok[:r] = ok[-r:] = False
        ok[:, :c] = ok[:, -c:] = False
        target = np.flatnonzero(ok).astype("i4")
        source = target[None, :] + (x + width * y)[:, None]
        if not mask.all():
            keep = np.all((box(mask, 11).ravel()[source] == 121), axis=0)
            source, target = source[:, keep], target[keep]
        return cls(target, source, (height, width))

    def score(self, truth: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        """Return pairs for FSS and its spatially centered counterpart.

        Subtracting each window field's target-sample mean tests whether
        its spatial pattern lines up, independent of the two means.
        """
        if truth.shape != self.raster or forecast.shape != self.raster:
            raise ValueError("Different patch")
        if not len(self.target):
            return np.zeros((len(POSITIONS), 4))
        a = box(truth, 11).ravel()[self.target].astype("d") / 121
        if not forecast.any():
            pivot = (a * a).sum()
            return np.tile(
                [0, pivot, 0, max(0, pivot - a.sum() ** 2 / len(a))],
                (len(POSITIONS), 1),
            )
        b = box(forecast, 11).ravel()[self.source].astype("d") / 121
        sq = (a * a).sum() + np.einsum("ij,ij->i", b, b)
        cross = 2 * np.einsum("ij,j->i", b, a)
        x, y = a.sum(), b.sum(axis=1)
        return np.column_stack(
            (
                cross,
                sq,
                cross - 2 * x * y / len(a),
                np.maximum(0, sq - (x * x + y * y) / len(a)),
            )
        )


def centers(event: np.ndarray, valid: np.ndarray, minimum: int) -> tuple:
    """Visible, 8-connected features and contact with the measurement boundary."""
    n, labels, stats, xy = cv2.connectedComponentsWithStats(
        (event & valid).astype("u1"), connectivity=8
    )
    indices = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= minimum)
    touches = np.zeros(n, bool)
    if len(indices):
        touches[labels[valid & (box(valid, 3) < 9)]] = True
    return xy[indices], touches[indices]


def pair_features(
    observed: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    matrix: np.ndarray,
    minimum: int = 121,
    max_km: float = 90.0,
) -> tuple:
    """Maximize pair count within radius, then minimize centroid separation.

    Keep features without a match in the denominator. The interior subset
    excludes either centroid's feature if it touches unmeasured cells.
    """
    a, ca = centers(observed, valid, minimum)
    b, cb = centers(predicted, valid, minimum)
    rel = (b[None, :, :] - a[:, None, :]) @ np.linalg.inv(matrix).T
    distances = np.linalg.norm(rel, axis=-1)
    eligible = distances <= max_km
    penalty = (min(len(a), len(b)) + 1) * (max_km + 1)
    i, j = linear_sum_assignment(np.where(eligible, distances, penalty))
    keep = eligible[i, j]
    i, j = i[keep], j[keep]
    interior = ~(ca[i] | cb[j])
    rows = np.column_stack([rel[i, j], distances[i, j], interior])
    return np.array(
        [
            len(a),
            len(b),
            len(rows),
            *rows[:, :3].sum(0),
            interior.sum(),
            *rows[interior, :3].sum(0),
        ]
    ), rows


def time_pair(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Three aligned frames, anchored first on radar and then on the forecast.

    Each row covers the same set of measured locations for all lags.
    If the forecast occurs early, radar a frame *later* will match it.
    """
    if len(y) != 3 or y.shape != x.shape or y.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Need a three-frame sequence")
    out = np.empty((2, 3, len(SCORES)))
    center = np.isfinite(y[1])
    common = np.isfinite(y).all(axis=0)
    for j, h in enumerate((-1, 0, 1)):
        out[0, j] = counts(y[1] >= 20, x[1 + h] >= 20, center)
        out[1, j] = counts(y[1 - h] >= 20, x[1] >= 20, common)
    return out
