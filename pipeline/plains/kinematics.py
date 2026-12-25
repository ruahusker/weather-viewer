"""Horizontal derivatives of FART's own wind and pressure fields.

The wind components are true east/north. The Albers grid has unequal local
scale factors, so compute a local Jacobian from the actual geographic centers
instead of treating a row as an east-west line. No forecast-file inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from .columns import GRAVITY, PRESSURES
from .thermo import mixing, virtual

KNOT = 1852.0 / 3600.0
FEET = 1.0 / 0.3048
EARTH_ROTATION = 7.292115e-5
MAJOR = 6378137.0
ECCENTRICITY_SQ = 0.00669438002290


def boundary_height(ground: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """First bulk Richardson crossing of 0.25, interpolated in height, feet AGL.

    Use forecast surface temperature and moisture, and zero wind at the
    ground as in the radiosonde bulk method. Heights below the ground cannot
    participate in the search. A missing crossing remains unreported.
    """
    limit = 0.25
    count = len(ground)
    depth = profile[:, :, 4] - ground[:, 5, None]
    ok = (PRESSURES < ground[:, :1]) & (depth > 0)
    theta0 = (
        virtual(ground[:, 1] + 273.15, mixing(ground[:, 2] + 273.15, ground[:, 0]))
        * (1000.0 / ground[:, 0]) ** 0.2854
    )
    theta = (
        virtual(profile[:, :, 0] + 273.15, mixing(profile[:, :, 1] + 273.15, PRESSURES))
        * (1000.0 / PRESSURES) ** 0.2854
    )
    wind2 = (profile[:, :, 2] ** 2 + profile[:, :, 3] ** 2) * KNOT**2
    ri = (
        GRAVITY
        * depth
        * (theta - theta0[:, None])
        / (theta0[:, None] * np.maximum(0.01, wind2))
    )
    ri = np.where(ok, ri, 0.0)
    crossing = ok & (ri >= limit)
    row = np.arange(count)
    upper = np.argmax(crossing, axis=1)
    lower = np.maximum(0, upper - 1)
    earlier = (upper > 0) & ok[row, lower]
    z0 = np.where(earlier, depth[row, lower], 0)
    r0 = np.where(earlier, ri[row, lower], 0)
    fraction = np.clip((limit - r0) / np.maximum(1.0e-6, ri[row, upper] - r0), 0, 1)
    value = (z0 + fraction * (depth[row, upper] - z0)) * FEET
    return np.where(
        crossing.any(1) & (value >= 0) & (value < 32000), value, np.nan
    ).astype(np.float32)


@dataclass(frozen=True)
class Geometry:
    """Inverse coordinate derivatives with ellipsoidal metric terms."""

    col_east: np.ndarray
    row_east: np.ndarray
    col_north: np.ndarray
    row_north: np.ndarray
    curvature: np.ndarray
    coriolis: np.ndarray
    mask: np.ndarray

    @classmethod
    def from_centers(
        cls, lon: np.ndarray, lat: np.ndarray, mask: np.ndarray
    ) -> Geometry:
        if (
            lon.shape != lat.shape
            or lat.shape != mask.shape
            or lon.ndim != 2
            or min(mask.shape) < 3
        ):
            raise ValueError("Irregular coordinate arrays")
        phi = np.deg2rad(lat.astype(np.float64))
        meridian = np.unwrap(np.deg2rad(lon.astype(np.float64)), axis=1)
        norm = 1.0 - ECCENTRICITY_SQ * np.sin(phi) ** 2
        normal = MAJOR / np.sqrt(norm)
        meridional = normal * (1.0 - ECCENTRICITY_SQ) / norm
        a = np.gradient(meridian, axis=1) * normal * np.cos(phi)
        b = np.gradient(meridian, axis=0) * normal * np.cos(phi)
        c = np.gradient(phi, axis=1) * meridional
        d = np.gradient(phi, axis=0) * meridional
        det = a * d - b * c
        if not np.all(np.isfinite(det)) or np.any(np.abs(det) < 1.0):
            raise ValueError("Degenerate derivative grid")
        fields = (
            d / det,
            -c / det,
            -b / det,
            a / det,
            np.tan(phi) / normal,
            2 * EARTH_ROTATION * np.sin(phi),
        )
        arrays = [np.asarray(x, np.float32) for x in fields]
        for x in arrays:
            x.flags.writeable = False
        return cls(*arrays, mask)

    def _vector(
        self, x: np.ndarray, y: np.ndarray, sigma: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Smooth over valid cells, preserving zero and the original missing mask."""
        valid = np.isfinite(x) & np.isfinite(y)
        cells = self.mask.copy()
        cells[self.mask] = valid
        weights = gaussian_filter(cells.astype(np.float32), sigma, mode="nearest")
        safe = np.maximum(weights, 1.0e-6)

        def component(values: np.ndarray) -> np.ndarray:
            grid = np.zeros(self.mask.shape, np.float32)
            grid[self.mask] = np.where(valid, values, 0)
            return gaussian_filter(grid, sigma, mode="nearest") / safe

        return component(x), component(y), cells & (weights >= 0.45)

    def _east(self, field: np.ndarray) -> np.ndarray:
        return self.col_east * np.gradient(field, axis=1) + self.row_east * np.gradient(
            field, axis=0
        )

    def _north(self, field: np.ndarray) -> np.ndarray:
        return self.col_north * np.gradient(
            field, axis=1
        ) + self.row_north * np.gradient(field, axis=0)

    def absolute_vorticity(
        self, east: np.ndarray, north: np.ndarray, sigma: float = 2.0
    ) -> np.ndarray:
        """Wind in m/s to absolute vertical vorticity in 10⁻⁵ s⁻¹."""
        u, v, known = self._vector(east, north, sigma)
        curl = self._east(v) - self._north(u) + u * self.curvature
        result = (curl + self.coriolis) * 1.0e5
        return np.where(known, result, np.nan)[self.mask]

    def pressure_motion(
        self, ground: np.ndarray, upper: np.ndarray, previous: np.ndarray
    ) -> np.ndarray:
        """700 hPa omega from the continuity equation, in Pa/s.

        Integrate wind across the pressure thickness from 700 hPa to the
        surface. Divergence of this flux includes the terrain boundary term.
        Add the local one-hour pressure tendency. This estimates mesoscale
        lift, not individual storm updrafts. Apply the same 15 km Gaussian
        to fluxes and tendency to suppress terrain-scale derivative noise.
        """
        p = ground[:, 0]
        above = p > 700
        last_p = p
        last_uv = ground[:, 3:5]
        flux = np.zeros((len(p), 2), np.float32)
        for i, mb in enumerate((925, 850, 700)):
            here = p > mb
            dp = np.maximum(last_p - mb, 0.0)
            uv = upper[:, i, 2:4]
            flux += np.where(here[:, None], (last_uv + uv) * dp[:, None], 0.0)
            last_uv = np.where(here[:, None], uv, last_uv)
            last_p = np.minimum(last_p, mb)
        # A zero flux at or above the 700 hPa terrain intersection is physical.
        flux *= 0.5 * KNOT * 100
        u, v, known = self._vector(flux[:, 0], flux[:, 1], 5.0)
        divergence = self._east(u) + self._north(v) - self.curvature * v
        tendency = np.zeros_like(divergence)
        tendency[self.mask] = (p - previous) / 36
        weights = gaussian_filter(self.mask.astype(np.float32), 5.0, mode="nearest")
        rate = gaussian_filter(tendency, 5.0, mode="nearest") / np.maximum(
            weights, 1.0e-6
        )
        return np.where(
            above & known[self.mask], (divergence + rate)[self.mask], np.nan
        )


@lru_cache(maxsize=1)
def geometry() -> Geometry:
    """Prepare immutable coefficients once for all forecast-hour workers."""
    from .domain import PROJECTED

    return Geometry.from_centers(*PROJECTED.grid(), PROJECTED.mask())
