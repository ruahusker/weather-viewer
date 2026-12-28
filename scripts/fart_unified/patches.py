"""Forecast-only 6 km column summaries on FART's national 15 km predictor boxes.

Keep global sampling phase when moving to a local radar scene. Point sampling
is the original mask-normalized bilinear interpolation. Footprint sampling
uses exact area intersections, including the half-column pieces at the edges.
No measurement footprints, score maps or echo intensities enter this code.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from pipeline.plains import extended_grid as grid
from scripts.fart_storm import physics

# All distances in the geometry are in 3 km cells. Each native 6 km column
# occupies two cells per axis. The old centers are global indices 2+5*k.
NODES = 28
SIDE = 32
DRIVERS = (
    "low_moisture_convergence",
    "peak_lift",
    "plume_energy",
    "deep_rh",
    "reduced_stability",
)
THRESHOLD = np.array([0.20, 0.05, 100.0, 0.75, -14.0], "f")
SCALE = np.array([0.25, 0.05, 125.0, 0.18, 9.0], "f")
SHIFT = np.array([0.0, 0.0, 0.0, 0.6, -20.0], "f")
VARIANTS = ("point", "mean", "tail")
WIDTH = 4 * len(DRIVERS) + 1
SELECT = [
    physics.FEATURES.index(k)
    for k in (
        "low_moisture_convergence",
        "peak_lift",
        "plume_energy",
        "low_rh",
        "mid_rh",
        "theta_gap",
    )
]


def forcing(x: np.ndarray) -> np.ndarray:
    """Larger values indicate stronger supply, ascent, instability or saturation."""
    if (
        x.ndim != 4
        or x.shape[1:] != (physics.SIZE, physics.SIZE, len(physics.FEATURES))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid physics")
    c, w, e, lo, mid, stability = (x[..., j].astype("f") for j in SELECT)
    return np.stack([c, w, e, np.minimum(lo, mid), -stability], -1)


def nodes(at: int) -> np.ndarray:
    start = (int(at) - 67) // 5 * 5 + 2
    return start + 5 * np.arange(NODES)


def footprint(delta: np.ndarray) -> np.ndarray:
    """Overlap of [-2.5,2.5] and [delta-1,delta+1], divided by target length."""
    return np.clip(3.5 - np.abs(delta), 0, 2).astype("f") / 5.0


def stencil(at: int, origin: int) -> tuple:
    center = nodes(at)
    if origin != at // 2 * 2 + 1 - physics.SIZE:
        raise ValueError("Wrong 6 km phase")
    # Four source centers span the largest possible support.
    source = (center - origin)[:, None] // 2 + np.arange(-1, 3)
    delta = origin + 2 * source - center[:, None]
    point = np.maximum(0, 1 - np.abs(delta) * 0.5).astype("f")
    box = footprint(delta)
    col = (at - 64 + 2 + 4 * np.arange(SIDE) - center[0]) / 5
    out = np.maximum(0, 1 - np.abs(col[:, None] - np.arange(NODES))).astype("f")
    if (
        source.min() < 0
        or source.max() >= physics.SIZE
        or not all(np.allclose(m.sum(1), 1) for m in (point, box, out))
    ):
        raise ValueError("Incomplete stencil")
    return source, point, box, out


def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[:, None, :, None] * b[None, :, None, :]).reshape(NODES, NODES, -1)


def percentile(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Inverse area CDF, normalized separately for each nonempty source box."""
    if x.ndim < 2 or weights.shape != x.shape[:-1] or (weights < 0).any():
        raise ValueError("Bad footprint")
    order = np.argsort(x, axis=-2)
    w = np.take_along_axis(weights[..., None], order, axis=-2)
    # Empty boxes are explicitly unavailable, even if a masked source is wet.
    total = weights.sum(-1)
    j = (np.cumsum(w, axis=-2) < (0.9 * total[..., None, None] - 1e-7)).sum(-2)
    idx = np.take_along_axis(order, j[..., None, :].clip(0, x.shape[-2] - 1), axis=-2)
    peak = np.take_along_axis(x, idx, axis=-2).squeeze(-2)
    return np.where(total[..., None] > 0, peak, 0.0)


def reduce(values: np.ndarray, weight: np.ndarray, kind: str) -> np.ndarray:
    """Point and area-mean controls repeat their one value across matched channels."""
    if (
        kind not in VARIANTS
        or values.shape[-1] != len(DRIVERS)
        or weight.shape != values.shape[:-1]
        or not np.isfinite(values).all()
        or (weight < 0).any()
    ):
        raise ValueError("Invalid aggregate")
    total = weight.sum(-1, keepdims=True)
    w = weight / np.maximum(total, 1e-6)
    mean = (values * w[..., None]).sum(-2)
    if kind == "tail":
        peak = np.where(w[..., None] > 0, values, -np.inf).max(-2)
        peak = np.where(total > 0, peak, 0)
        q = percentile(values, weight)
        frac = ((values > THRESHOLD) * w[..., None]).sum(-2)
    else:
        peak = q = mean
        frac = (mean > THRESHOLD).astype("f")
    parts = [np.arcsinh((a - SHIFT) / SCALE).clip(-5, 5) for a in (mean, peak, q)]
    return np.where(total > 0, np.concatenate([*parts, frac, total], -1), 0.0).astype(
        "f"
    )


@dataclass(frozen=True)
class Geometry:
    at: tuple[int, int]
    ids: np.ndarray
    point: np.ndarray
    area: np.ndarray
    r: np.ndarray
    c: np.ndarray
    valid: np.ndarray

    def remap(self, v: np.ndarray) -> np.ndarray:
        """Use identical 12 km sampling for all arms. Suppress unsupported nodes."""
        if v.shape != (NODES, NODES, WIDTH):
            raise ValueError("Bad node layout")
        use = self.valid & (v[..., -1] > 0)
        # Separable bilinear interpolation. Renormalize when a neighbor is missing.
        total = self.r @ use.astype("f") @ self.c.T
        a = self.r @ (v * use[..., None]).reshape(NODES, -1)
        b = a.reshape(SIDE, NODES, -1).transpose(0, 2, 1) @ self.c.T
        return np.where(
            total[..., None] > 0.249,
            b.transpose(0, 2, 1) / np.maximum(total[..., None], 0.01),
            0,
        )

    def summarize(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask.shape != (physics.SIZE, physics.SIZE) or mask.dtype != bool:
            raise ValueError("Physical domain required")
        m = mask.ravel()[self.ids]
        out = []
        for v in forcing(x):
            values = v.reshape(-1, len(DRIVERS))[self.ids]
            out.append(
                np.stack(
                    [
                        self.remap(
                            reduce(
                                values,
                                m * (self.point if k == "point" else self.area),
                                k,
                            )
                        )
                        for k in VARIANTS
                    ]
                )
            )
        return np.stack(out).astype("f2")


def geometry(
    at: tuple[int, int], offset: tuple[int, int], valid: np.ndarray
) -> Geometry:
    if valid.shape != (NODES, NODES) or valid.dtype != bool:
        raise ValueError("Wrong domain")
    y, p, r, a = stencil(at[0], offset[0])
    x, q, c, b = stencil(at[1], offset[1])
    ids = (y[:, None, :, None] * physics.SIZE + x[None, :, None, :]).reshape(
        NODES, NODES, -1
    )
    return Geometry(at, ids, outer(p, q), outer(r, c), a, b, valid)


@lru_cache(maxsize=200)
def location(at: tuple[int, int], offset: tuple[int, int]) -> Geometry:
    r, c = (nodes(v) for v in at)
    domain = grid.mask()
    ok = (
        (r[:, None] >= 0)
        & (r[:, None] < len(domain))
        & (c[None] >= 0)
        & (c[None] < domain.shape[1])
    )
    valid = (
        ok & domain[np.ix_(r.clip(0, len(domain) - 1), c.clip(0, domain.shape[1] - 1))]
    )
    return geometry(at, offset, valid)
