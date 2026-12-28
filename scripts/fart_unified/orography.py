"""Flow across static terrain on FART's 12 km grid, independently of radar coverage."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.kinematics import KNOT
from scripts.fart_unified import features as f

MPH = 1609.344 / 3600.0
CHANNELS = (
    "slope",
    "w10",
    "w_low",
    "lift",
    "lift_sin",
    "lift_cos",
    "slope_sin",
    "slope_cos",
)


def derivative(z: np.ndarray, axis: int) -> np.ndarray:
    """Use a one-sided difference where the other neighbor is unavailable."""
    if z.ndim != 2 or axis not in (0, 1):
        raise ValueError("Expected an elevation field")
    a, b = (
        np.take(z, np.arange(z.shape[axis] - 2), axis=axis),
        np.take(z, np.arange(2, z.shape[axis]), axis=axis),
    )
    c = np.take(z, np.arange(1, z.shape[axis] - 1), axis=axis)
    delta = np.where(
        np.isfinite(a) & np.isfinite(b),
        (b - a) / 2,
        np.where(np.isfinite(b), b - c, c - a),
    )
    return np.where(np.isfinite(c) & np.isfinite(delta), delta, 0.0)


def slopes(z: np.ndarray, projection: np.ndarray) -> np.ndarray:
    if projection.shape != (*np.asarray(z.shape) - 2, 4):
        raise ValueError("One cell halo required")
    dc = derivative(z, 1)[1:-1, :]
    dr = derivative(z, 0)[:, 1:-1]
    p = projection / (3600 * KNOT * f.STEP)
    return np.stack(
        (dc * p[..., 0] + dr * p[..., 1], dc * p[..., 2] + dr * p[..., 3]), -1
    ).astype("f")


@lru_cache(maxsize=150)
def geometry(site: str, rotated: bool) -> np.ndarray:
    loc = f.tile(site)
    # 12 km boxes around the exact 3 km centers share a half-width boundary pixel.
    y = loc.row[0, 0] + f.STEP * np.arange(-1, f.SIDE + 1)
    x = loc.col[0, 0] + f.STEP * np.arange(-1, f.SIDE + 1)
    v = np.arange(-2, 3)
    i, j = (
        y[:, None, None, None] + v[None, None, :, None],
        x[None, :, None, None] + v[None, None, None, :],
    )
    ok = (i >= 0) & (i < grid.HEIGHT) & (j >= 0) & (j < grid.WIDTH)
    i = i.clip(0, grid.HEIGHT - 1)
    j = j.clip(0, grid.WIDTH - 1)
    ok &= grid.mask()[i, j]
    side = np.array([0.5, 1, 1, 1, 0.5], "f")
    a = ok * np.outer(side, side)
    count = a.sum((2, 3))
    height = (a * np.where(ok, grid.terrain()[i, j], 0.0)).sum((2, 3))
    z = np.where(count >= 8, height / count.clip(min=1), np.nan)
    slope = slopes(z, loc.projection)
    if rotated:
        # Reversing just valid locations preserves the gradient distribution at coasts.
        use = np.isfinite(z[1:-1, 1:-1])
        slope[use] = slope[use][::-1]
    slope.flags.writeable = False
    return slope


def forcing(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Surface input is mph and the above-ground 850 hPa wind is knots."""
    if x.shape[:-1] != g.shape[:-1] or x.shape[-1] < len(f.WX) or g.shape[-1] != 2:
        raise ValueError("Unaligned wind and terrain")

    def flow(k: int, unit: float) -> np.ndarray:
        v = x[..., k : k + 2].astype("f") * f.SCALE[k : k + 2] + f.SHIFT[k : k + 2]
        return (v * g).sum(-1) * unit

    u = flow(5, MPH)
    v = np.where(x[..., f.WX.index("above850")] > 0.5, flow(22, KNOT), u)
    strength = np.arcsinh(np.hypot(g[..., 0], g[..., 1]) / 0.005)
    lift = np.arcsinh(np.maximum(0, (u + v) * 0.5) / 0.03)
    sin = x[..., f.WX.index("local_sin")]
    cos = x[..., f.WX.index("local_cos")]
    a = np.stack(
        (
            strength,
            np.arcsinh(u / 0.03),
            np.arcsinh(v / 0.03),
            lift,
            lift * sin,
            lift * cos,
            strength * sin,
            strength * cos,
        ),
        -1,
    )
    return (
        np.where(x[..., f.WX.index("valid"), None] > 0.5, a, 0.0)
        .clip(-6.0, 6.0)
        .astype("f2")
    )


def inputs(x: np.ndarray, s: np.ndarray, rotated: bool = False) -> np.ndarray:
    if len(s) != len(x):
        raise ValueError("Incomplete locations")
    return forcing(x, np.stack([geometry(str(site), rotated) for site in s]))
