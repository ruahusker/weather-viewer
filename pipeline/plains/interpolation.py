"""Local spatial analysis of station forecasts at the native cell centers."""

from __future__ import annotations

import logging
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .archive import catalog
from .coverage import NATIONAL
from .domain import grid, mask, terrain
from .records import History, basis, coordinates, target_ids

if TYPE_CHECKING:
    from .local_bias import Layout

LOG = logging.getLogger(__name__)
SURFACE_NEIGHBORS = 21
SURFACE_PROJECTION = "albers-3km-21-v1" if NATIONAL else "local-plane-21-v2"


def xy(sites: np.ndarray) -> np.ndarray:
    """Local planar approximation in km, centered on the output region."""
    if NATIONAL:
        from .national_grid import transform

        return np.column_stack(transform().transform(sites[:, 0], sites[:, 1])) * 0.001
    return (sites[:, :2] + [97, -40]) * [85.2, 111.2]


def neighbors(
    source: np.ndarray,
    query: np.ndarray,
    k: int = 14,
    softness: float = 0.40,
    skip: bool = False,
    adaptive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Locally linear regression with distance taper and a slope penalty.

    Near data gaps, fitting an unconstrained plane can extrapolate sharply.
    Limit negative weights and renormalize so constants remain constant.
    """
    if not np.isfinite(softness) or softness <= 0 or len(source) < k + int(skip):
        raise ValueError("Unsupported interpolation neighborhood")
    p, q = xy(source), xy(query)
    distance, ids = cKDTree(p).query(q, k=k + int(skip))
    if skip:
        # For fitting elevation effects, a station may not be its own neighbor.
        if not np.all(distance[:, 0] < 1):
            raise ValueError("Expected co-located validation sites")
        distance, ids = distance[:, 1:], ids[:, 1:]
    scale = distance[:, -1:].clip(1)
    r = distance / scale
    # A nearby instrument carries local detail. In large gaps several
    # surrounding stations give a better estimate than the single closest.
    # Normalize by local station spacing so the map changes continuously.
    width = softness * 0.35
    if adaptive:
        width = width / 0.40 * (0.21 + 1.40 * -np.expm1(-((r[:, :1] / 0.20) ** 2)))
    w = (1 - r * r) ** 3 / (r * r + width**2)
    w /= w.sum(axis=1, keepdims=True)
    delta = (p[ids] - q[:, None, :]) / scale[..., None]
    center = np.einsum("ik,ikd->id", w, delta)
    delta -= center[:, None, :]
    cov = np.einsum("ik,ikd,ikc->idc", w, delta, delta)
    slope = np.linalg.solve(cov + np.eye(2) * 0.012, center[..., None])
    corrected = w * (1.0 - (delta @ slope).squeeze(-1))
    corrected = np.maximum(corrected, -0.04)
    return ids, (corrected / corrected.sum(axis=1, keepdims=True)).astype(np.float32)


def matrix(
    source: np.ndarray, query: np.ndarray, k: int = 14, softness: float = 0.40, adaptive: bool = False
) -> sparse.csr_matrix:
    """Build a reusable projection in bounded-size batches."""
    blocks = []
    for section in np.array_split(query, max(1, (len(query) + 8191) // 8192)):
        ids, weights = neighbors(source, section, k, softness, adaptive=adaptive)
        indptr = np.arange(0, ids.size + 1, k, dtype=np.int32)
        blocks.append(
            sparse.csr_matrix((weights.ravel(), ids.ravel(), indptr), shape=(len(ids), len(source)))
        )
    return sparse.vstack(blocks, format="csr")


def terrain_features(t: np.ndarray, speed: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Season, time of day, mixing and radiative cooling indicators."""
    harmonics = basis(t)[:, [0, 1, 2, 5, 6, 7, 8]]
    clock = np.broadcast_to(harmonics[:, None], (*speed.shape, harmonics.shape[1]))
    mixing = np.clip((speed - 8) / 8, -1, 1.5)
    cloud = (cover - 50) / 50
    return np.concatenate(
        (
            clock,
            mixing[..., None],
            cloud[..., None],
            clock[:, :, 3:5] * mixing[..., None],
            clock[:, :, 3:5] * cloud[..., None],
        ),
        axis=-1,
    )


def fit_terrain(history: History, path: Path, stride: int = 7) -> np.ndarray:
    """Estimate lapse rates from leave-one-station-out errors in past reports."""
    sites = catalog()["surface"]
    subset = target_ids(sites)
    local = target_ids(sites, in_state=True)
    coords = coordinates(sites)
    ids, weights = neighbors(coords[subset], coords[local], skip=True)
    src = subset[ids]
    blocks, residuals = [], []
    for offset in range(0, len(history.surface), 256 * stride):
        rows = np.arange(offset, min(len(history.surface), offset + 256 * stride), stride)
        values = history.surface[rows[:, None, None], src].astype(np.float32)[..., [0, 1, 4, 9]]
        valid = np.isfinite(values).all(-1)
        w = weights * valid
        total = w.sum(axis=2)
        w /= np.maximum(total[..., None], 0.3)
        base = np.einsum("bnk,bnkd->bnd", w, np.nan_to_num(values))
        dz = (coords[local, 2] - (w * coords[src, 2]).sum(-1)) / 100
        features = terrain_features(history.start + rows, base[..., 2], base[..., 3])
        errors = history.surface[rows[:, None], local, :2].astype(np.float32) - base[..., :2]
        ok = (total > 0.85) & (np.abs(dz) < 2.5) & (np.abs(errors) < 12).all(-1)
        blocks.append((features * dz[..., None])[ok])
        residuals.append(errors[ok])
    x, y = np.concatenate(blocks), np.concatenate(residuals)
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1000, x.T @ y).astype(np.float32)
    LOG.info("Fit terrain to %d leave-one-out pairs, reference F/100m %s", len(y), coef[0])
    np.save(path, coef)
    return coef


class Analysis:
    """Reusable sparse interpolation to either raster centers or verification cells."""

    def __init__(
        self,
        ids: np.ndarray,
        rows: tuple[np.ndarray, np.ndarray] | None = None,
        upper: bool = True,
        softness: float = 0.40,
    ) -> None:
        sites = catalog()
        lon, lat = grid()
        self.index = np.where(mask()) if rows is None else rows
        points = np.column_stack((lon[self.index], lat[self.index]))
        surface = coordinates(sites["surface"])[ids]
        self.field = matrix(surface, points, k=SURFACE_NEIGHBORS, softness=softness, adaptive=True)
        self.dz = np.clip((terrain()[self.index] - self.field @ surface[:, 2]) / 100, -3.0, 3.0)
        self.elev = terrain()[self.index]
        if upper:
            self.aloft = matrix(coordinates(sites["balloons"]), points, k=13, softness=1.15)

    @cached_property
    def layout(self) -> Layout:
        from .local_bias import Layout

        return Layout.make(
            np.column_stack([a[self.index] for a in grid()] + [self.elev]).astype(np.float32)
        )

    def subset(self, rows: np.ndarray) -> Analysis:
        """Restrict a prepared grid to the cells with observations for a given case."""
        part = object.__new__(Analysis)
        part.index = tuple(axis[rows] for axis in self.index)
        part.field = self.field[rows]
        part.dz = self.dz[rows]
        part.elev = self.elev[rows]
        if "layout" in vars(self):
            part.layout = self.layout.subset(rows)
        if hasattr(self, "aloft"):
            part.aloft = self.aloft[rows]
        return part

    def surface(self, data: np.ndarray, times: np.ndarray, coef: np.ndarray | None) -> np.ndarray:
        """Data shape is (time, site, channel). Returned values are only in state."""
        shape = (self.field.shape[0], len(data), data.shape[-1])
        packed = data.transpose(1, 0, 2).reshape(self.field.shape[1], -1)
        field = (self.field @ packed).reshape(shape).transpose(1, 0, 2)
        if coef is not None:
            features = terrain_features(times, field[:, :, 4], field[:, :, 7])
            rates = np.clip(features @ coef, -1.9, 1.2)
            field[:, :, :2] += rates * self.dz[None, :, None]
        return field


if __name__ == "__main__":
    import argparse
    from datetime import datetime

    from .observations import hour
    from .records import training_surface

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Fit the leave-one-site-out terrain adjustment")
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", default="2014-01-01" if NATIONAL else "2005-01-01")
    ap.add_argument("--split", default="2025-01-01")
    ap.add_argument("--stride", type=int, default=19)
    args = ap.parse_args()
    a, b = (hour(datetime.fromisoformat(v + "T00:00Z")) for v in (args.start, args.split))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fit_terrain(History(a, training_surface(a, b - 1), np.empty(0)), args.out, stride=args.stride)
