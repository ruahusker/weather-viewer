"""Bounded surface error correction learned on earlier station-pixel replays.

A regularized regional regression adjusts recurring errors by valid hour,
season and forecast weather. A separate fit for each station estimates the
remaining local response. Interpolate the coefficients first so an entire
map, a single verification pixel and a daily history use the same equation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .archive import catalog
from .coverage import HORIZON, NATIONAL
from .domain import grid, station_pixel, terrain
from .interpolation import matrix, xy
from .records import basis, target_ids

# All periods are forecast hours, inclusive. Smoothly interpolate the fitted
# responses between the mean leads in the development sample.
GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48))
if NATIONAL:
    GROUPS += ((49, 60),)
if HORIZON == 84:
    GROUPS += ((61, 72), (73, 84))
N_FEATURES = 20
LOCAL = (0, 6, 7, 8, 9, 10, 11, 12, 15)
CAP = np.array([2.5, 2.5, 3.0, 3.0, 2.5, 3.5, 1.6], np.float32)
SCALE = np.array([6, 6, 8, 8, 6, 10, 4], np.float32)
FIELDS = len(CAP)


@lru_cache(maxsize=1)
def locations() -> tuple[np.ndarray, np.ndarray]:
    """Observation IDs and actual display pixel centers in catalog order."""
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    indices = [station_pixel(sites[i]["lat"], sites[i]["lon"]) for i in ids]
    if None in indices:
        raise ValueError("Unexpected station outside the output domain")
    rows = tuple(np.array(indices).T)
    pts = np.column_stack([a[rows] for a in (*grid(), terrain())]).astype(np.float32)
    return ids, pts


@dataclass
class Layout:
    points: np.ndarray
    weights: csr_matrix
    prepared: tuple[Correction, np.ndarray] | None = None

    @classmethod
    def make(cls, points: np.ndarray) -> Layout:
        """Local variation should decay in gaps, especially near the state line."""
        _, sites = locations()
        projection = matrix(sites, points, k=14, softness=0.25)
        distance = cKDTree(xy(sites)).query(xy(points))[0]
        taper = np.exp(-0.5 * (distance / 55.0) ** 2).astype(np.float32)
        return cls(points, projection.multiply(taper[:, None]).tocsr())

    def subset(self, ids: np.ndarray) -> Layout:
        prepared = None
        if self.prepared:
            correction, table = self.prepared
            prepared = correction, table[:, ids]
        return Layout(self.points[ids], self.weights[ids], prepared)

    def prepare(self, correction: Correction) -> None:
        """Preproject compact sets of gauges reused across daily replays."""
        if len(self.points) > 4096:
            return
        projected = self.weights @ correction.local.transpose(1, 0, 2, 3).reshape(self.weights.shape[1], -1)
        self.prepared = (
            correction,
            projected.reshape(len(self.points), len(correction.local), len(LOCAL), FIELDS).swapaxes(0, 1),
        )


def features(f: np.ndarray, when: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Construct the design without reference to subsequent reports."""
    lon, lat, z = points.T
    clock = basis(when)
    values = [
        np.ones_like(f[..., 0]),
        (lon + 97) / (22 if NATIONAL else 6),
        (lat - 40) / (10 if NATIONAL else 4),
        (z - 400) / 400,
        *(clock[..., k, None] for k in (1, 2, 5, 6)),
        (f[..., 0] - 56) / 21,
        (f[..., 1] - 43) / 21,
        f[..., 2] / 9,
        f[..., 3] / 9,
        (f[..., 4] - 10) / 6,
        (f[..., 5] - 13) / 8,
        (f[..., 6] - 15) / 9,
        (f[..., 7] - 50) / 40,
        (f[..., 8] - 9) / 2,
        (f[..., 9] - 4) / 3,
        np.sqrt(f[..., 10]) * 3,
        np.sqrt(f[..., 17]) * 2,
    ]
    x = np.stack(np.broadcast_arrays(*values), axis=-1, dtype=np.float32)
    return np.clip(x, -4, 4, out=x)


def regress(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shrink local estimates and omit missing measurements for each variable."""
    flat = x.reshape(-1, x.shape[-1])
    delta = np.clip(y, -SCALE, SCALE).reshape(-1, FIELDS)
    common = np.zeros((N_FEATURES, FIELDS), np.float32)
    coeff = np.zeros((y.shape[-2], len(LOCAL), FIELDS), np.float32)
    for j in range(FIELDS):
        ok = np.isfinite(delta[:, j])
        if ok.sum() < 500:
            continue
        design = flat[ok]
        common[:, j] = np.linalg.solve(
            design.T @ design + 0.06 * len(design) * np.eye(N_FEATURES), design.T @ delta[ok, j]
        )
    error = (delta - flat @ common).reshape(-1, len(coeff), FIELDS).transpose(1, 0, 2)
    predictors = x[..., LOCAL].reshape(-1, len(coeff), len(LOCAL)).transpose(1, 0, 2)
    for j in range(FIELDS):
        known = np.isfinite(error[..., j])
        design = predictors * known[..., None]
        tr = design.transpose(0, 2, 1)
        gram = tr @ design + 0.16 * design.shape[1] * np.eye(len(LOCAL))
        rhs = tr @ np.nan_to_num(error[..., j, None])
        coeff[..., j] = np.linalg.solve(gram, rhs)[..., 0]
    return common, coeff


@dataclass
class Correction:
    common: np.ndarray
    local: np.ndarray

    @classmethod
    def load(cls, src: dict, *, horizon: int = HORIZON) -> Correction:
        n = len(locations()[0])
        fitted = cls(src["common"], src["local"])
        if (
            fitted.common.shape != (horizon + 1, N_FEATURES, FIELDS)
            or fitted.local.shape != (horizon + 1, n, len(LOCAL), FIELDS)
            or any(not np.isfinite(f).all() or f[0].any() for f in (fitted.common, fitted.local))
        ):
            raise ValueError("Invalid local calibration")
        return fitted

    def apply(
        self, predictions: np.ndarray, leads: np.ndarray, valid: np.ndarray | int, layout: Layout
    ) -> None:
        """Adjust predictions in place. F00 always remains the observation analysis."""
        if predictions.shape[-2] != len(layout.points):
            raise ValueError("Wrong calibration grid")
        f = predictions.reshape(-1, *predictions.shape[-2:])
        hrs = np.broadcast_to(leads, predictions.shape[:-2]).ravel()
        times = np.broadcast_to(valid, predictions.shape[:-2]).ravel()
        if not np.issubdtype(times.dtype, np.integer):
            raise ValueError("Expected integer UTC hour")
        if layout.prepared and layout.prepared[0] is self and len(f) * len(layout.points) <= 65536:
            x = features(f, times, layout.points)
            shift = x @ self.common[hrs]
            shift += np.einsum("tsc,tscj->tsj", x[..., LOCAL], layout.prepared[1][hrs], optimize=True)
            f[..., :FIELDS] += np.clip(shift, -CAP, CAP)
            return
        # Group by lead to share spatial coefficients across many issue
        # times in a replay. Keep publication memory bounded for full grids.
        for h in np.unique(hrs):
            if not h:
                continue
            idx = np.flatnonzero(hrs == h)
            per_cell = layout.weights @ self.local[h].reshape(self.local.shape[1], -1)
            coeff = per_cell.reshape(len(layout.points), len(LOCAL), FIELDS)
            block = max(1, 65536 // len(layout.points))
            for start in range(0, len(idx), block):
                rows = idx[start : start + block]
                x = features(f[rows], times[rows], layout.points)
                shift = x @ self.common[h]
                shift += np.einsum("tsc,scj->tsj", x[..., LOCAL], coeff, optimize=True)
                f[rows, :, :FIELDS] += np.clip(shift, -CAP, CAP)


def fit(sample: dict, select: slice | np.ndarray) -> Correction:
    ids, points = locations()
    if not np.array_equal(ids, sample["ids"]):
        raise ValueError("Unexpected station order for local calibration")
    centers, common, local = [], [], []
    times = sample["times"][select]
    for low, high in GROUPS:
        which = np.flatnonzero((sample["leads"] >= low) & (sample["leads"] <= high))
        if not len(which):
            raise ValueError("Missing lead band for local calibration")
        leads = sample["leads"][which]
        ix = np.ix_(np.arange(len(sample["times"]))[select], which)
        pred = sample["pred"][ix]
        x = features(pred, times[:, None] + leads, points)
        a, b = regress(x, sample["obs"][ix][..., :FIELDS] - pred[..., :FIELDS])
        centers.append(leads.mean())
        common.append(a)
        local.append(b)

    def expand(values: list[np.ndarray]) -> np.ndarray:
        eye = np.eye(len(values))
        weights = np.stack([np.interp(np.arange(HORIZON + 1), centers, col) for col in eye], axis=-1)
        weights[0] = 0
        return np.tensordot(weights.astype(np.float32), np.stack(values), axes=1)

    return Correction(expand(common), expand(local))
