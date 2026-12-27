"""Private station-scale tests of pressure, convergence and thermal gradients.

Fit an affine surface in local east and north coordinates. A centered
Gaussian estimate of the gradient is inexpensive even over the full network
and avoids interpreting denser station sampling to the east as a pressure
gradient. A pressure change or surface wind divergence is evidence, never a
direct measurement of vertically integrated mass convergence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

RADIUS = 6371.0
BLOCK = 16


def unit(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not np.isfinite(coords).all()
        or np.any(abs(coords[:, :2]) > [180, 90])
    ):
        raise ValueError("Invalid station coordinates")
    lon, lat = np.deg2rad(coords[:, :2]).T
    ex = np.column_stack([-np.sin(lon), np.cos(lon), np.zeros(len(lat))])
    pos = np.column_stack(
        [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)]
    )
    return pos, ex, np.cross(pos, ex)


@dataclass
class Operator:
    mean: csr_matrix
    east: csr_matrix
    north: csr_matrix
    rank: np.ndarray

    @classmethod
    def create(cls, location: np.ndarray, length: float, width: int) -> Operator:
        """Mean and slope per 100 km. Locations in lon, lat, elevation order."""
        if not 15 <= length <= 1800 or not 6 <= width <= len(location):
            raise ValueError("Invalid station stencil")
        n = len(location)
        pos, x, y = unit(location)
        dist, col = cKDTree(pos).query(pos, k=width)
        dr = (pos[col] - pos[:, None]) * (RADIUS / 100.0)

        def project(u: np.ndarray) -> np.ndarray:
            return np.einsum("ijk,ik->ij", dr, u)

        # Downweight remote stations. Modest ridge damps unreliable slopes
        # on an edge where all well supported sites lie on a single line.
        d = dist * RADIUS / length
        weights = np.exp(-0.5 * d**2)
        weights /= weights.sum(axis=1, keepdims=True)
        vec = np.stack([project(x), project(y)], axis=-1)
        vec -= np.einsum("ij,ijk->ik", weights, vec)[:, None]
        cov = np.einsum("ij,ijk,ijl->ikl", weights, vec, vec)
        a, b = np.linalg.eigvalsh(cov).T
        reg = (0.11 * length / 100.0) ** 2
        inverse = np.linalg.inv(cov + np.eye(2) * reg)
        coefficients = weights[..., None] * np.einsum("ijk,ikl->ijl", vec, inverse)

        def matrix(w: np.ndarray) -> csr_matrix:
            indices = np.arange(0, n * width + 1, width)
            mat = csr_matrix(
                (w.ravel().astype("f"), col.ravel(), indices), shape=(n, n)
            )
            mat.eliminate_zeros()
            return mat

        return cls(
            matrix(weights),
            matrix(coefficients[..., 0]),
            matrix(coefficients[..., 1]),
            (a / (b + reg)).astype("f"),
        )

    def apply(self, x: np.ndarray, gradients: bool = True) -> tuple[np.ndarray, ...]:
        if x.ndim != 3 or x.shape[1] != self.mean.shape[0] or not np.isfinite(x).all():
            raise ValueError("Unpaired field")
        n, s, m = x.shape
        f = x.transpose(1, 0, 2).reshape(s, -1).astype("f", copy=False)
        mats = (self.mean, self.east, self.north) if gradients else (self.mean,)
        return tuple((mat @ f).reshape(s, n, m).transpose(1, 0, 2) for mat in mats)


class Predictors:
    """Predictors use just three forecast hours from the same FART launch."""

    def __init__(self, locations: np.ndarray):
        self.local = Operator.create(locations, 185.0, 64)
        self.wide = Operator.create(locations, 510.0, 280)
        self.lat = locations[:, 1].astype("f")
        self.z = locations[:, 2].astype("f")

    def matrix(
        self, data: np.ndarray, lead: np.ndarray, valid: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        if (
            data.shape != (len(lead), 3, len(self.lat), 7)
            or valid.shape != lead.shape
            or not np.isfinite(data).all()
            or np.any((lead < 13) | (lead > 60))
        ):
            raise ValueError("Need finite F00, Fxx-6, Fxx station fields")
        fields = {}
        start, prior, end = np.moveaxis(data, 1, 0)
        t, d, u, v, s, peak, p = np.moveaxis(end, -1, 0)
        time = valid[:, None]
        phase = 2.0 * np.pi * (time / (365.2425 * 24.0))

        def add(name: str, arr: np.ndarray) -> None:
            if name in fields:
                raise ValueError("Duplicate field")
            fields[name] = np.broadcast_to(arr, p.shape)

        add("lead", lead[:, None])
        add("cold", np.cos(phase))
        add("cycle", np.sin(phase))
        add("solar_a", np.sin(time * np.pi / 12.0))
        add("solar_b", np.cos(time * np.pi / 12.0))
        add("pressure", p)
        add("pressure_start", start[..., 6])
        add("pressure_trend", p - prior[..., 6])
        add("temperature", t)
        add("change", t - prior[..., 0])
        add("warming", t - start[..., 0])
        add("dewfall", d - prior[..., 1])
        add("deficit", t - d)
        add("terrain", self.z)
        add("terrain_temp", (t - 50.0) * self.z)
        add("latitude", self.lat)
        add("speed", s)
        add("gust", peak - s)
        add("east", u)
        add("north", v)
        # The approximation to advective change uses 6 h, winds in mph
        # and pressure or temperature slopes per 100 km.
        scale = 6.0 * 1.609344 / 100.0
        for epoch, hist in (("now", end), ("init", start)):
            selected = hist[..., [6, 0, 1, 2, 3]]
            mean, dx, dy = self.local.apply(selected)
            broad, bx, by = self.wide.apply(selected[..., [0, 1, 3, 4]])
            p0, t0, _d0, u0, v0 = np.moveaxis(mean, -1, 0)
            add(epoch + "_curvature", p0 - broad[..., 0])
            add(epoch + "_contrast", hist[..., 6] - p0)
            add(epoch + "_tempcontrast", hist[..., 0] - t0)
            add(epoch + "_winddiff", hist[..., 4] - np.hypot(u0, v0))
            add(epoch + "_press_adv", -scale * (dx[..., 0] * u0 + dy[..., 0] * v0))
            add(epoch + "_heat_adv", -scale * (dx[..., 1] * u0 + dy[..., 1] * v0))
            add(epoch + "_moist_adv", -scale * (dx[..., 2] * u0 + dy[..., 2] * v0))
            add(epoch + "_convergence", -scale * (dx[..., 3] + dy[..., 4]))
            add(epoch + "_rotation", scale * (dx[..., 4] - dy[..., 3]))
            add(epoch + "_press_x", dx[..., 0])
            add(epoch + "_press_y", dy[..., 0])
            add(epoch + "_pressure_gradient", np.hypot(dx[..., 0], dy[..., 0]))
            add(epoch + "_wide_press", broad[..., 0])
            add(epoch + "_regional", broad[..., 0].mean(axis=1, keepdims=True))
            add(
                epoch + "_wide_adv",
                -scale * (bx[..., 0] * broad[..., 2] + by[..., 0] * broad[..., 3]),
            )
            add(epoch + "_wide_convergence", -scale * (bx[..., 2] + by[..., 3]))
            add(epoch + "_wide_rotation", scale * (bx[..., 3] - by[..., 2]))
            add(epoch + "_wide_press_x", bx[..., 0])
            add(epoch + "_wide_press_y", by[..., 0])
            add(epoch + "_wide_temp_x", bx[..., 1])
            add(epoch + "_wide_temp_y", by[..., 1])
            add(epoch + "_westerlies", broad[..., 2])
            add(epoch + "_southerlies", broad[..., 3])
        return np.stack(list(fields.values()), axis=-1).astype("f"), list(fields)
