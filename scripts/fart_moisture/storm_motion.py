"""Forecast-only storm motion tests on projected 3 km grids.

The pressure column is from a single FART issue. Horizontal winds are true
east and north in knots. Form a pressure-weighted steering vector, then
rotate it into the map coordinates using local derivatives. Terrain removes
levels from both the numerator and denominator. No echo labels enter here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import lift, spatial_air
from scripts.fart_moisture.diagnostics import AREA
from scripts.fart_moisture.environment import STRIDE, TILE

LAYERS = {
    "shallow": (1.0, 2.0, 1.0, 0.0, 0.0),
    "middle": (0.0, 1.0, 2.0, 1.0, 0.0),
    "deep": (0.25, 1.125, 1.75, 1.5, 0.5),
    "upper": (0.0, 0.0, 1.0, 2.0, 1.0),
    "700": (0.0, 0.0, 1.0, 0.0, 0.0),
}


def pixels(shape: tuple[int, int]) -> np.ndarray:
    y, x = np.indices(shape, dtype="f")
    return np.stack((x, y), axis=-1)


def sample(field: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Pull a field back by one hour, with zero support outside the domain."""
    if (
        field.shape[:2] != cells.shape[:2]
        or cells.shape[-1] != 2
        or cells.dtype != np.float32
    ):
        raise ValueError("Unaligned velocity")
    return cv2.remap(
        field,
        pixels(field.shape[:2]) - cells,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def capped(field: np.ndarray, maximum: float = 34.0) -> np.ndarray:
    """Limit magnitude, maintaining direction. Units are fine cells per hour."""
    if (
        field.ndim != 3
        or field.shape[-1] != 2
        or maximum <= 0
        or not np.isfinite(field).all()
    ):
        raise ValueError("Bad steering current")
    speed = np.hypot(field[..., 0], field[..., 1])
    return field * (maximum / np.maximum(speed, maximum))[..., None]


@dataclass
class Wind:
    sampler: Interpolation
    vectors: np.ndarray
    valid: np.ndarray
    legacy: np.ndarray

    @classmethod
    def read(
        cls, g: Geometry, raw: np.ndarray, sampler: Interpolation, stride: int = STRIDE
    ) -> Wind:
        """raw has actual surface pressure in hPa, followed by surface fields and 5 profiles."""
        if (
            raw.shape != (*g.mask.shape, 31)
            or raw.dtype != np.float32
            or not np.array_equal(g.mask, sampler.mask)
            or stride != 5
            or not np.isfinite(raw[..., 0][g.mask]).all()
            or np.any(raw[..., 0][g.mask] < 200.0)
        ):
            raise ValueError("Invalid steering column")
        vectors = []
        valid = []
        for index in range(5):
            level, allowed = spatial_air.state(raw, index, g.mask)
            vectors.append(spatial_air.grid_rate(g, level) * stride)
            valid.append(allowed)
        # Exactly the historical displacement convention for the control.
        old = np.where(
            g.mask[..., None] & (raw[..., 20:21] > raw[..., 5:6]), raw[..., 18:20], 0.0
        )
        return cls(
            sampler, np.stack(vectors).astype("f"), np.stack(valid), np.nan_to_num(old)
        )

    @classmethod
    def from_patch(cls, row: dict) -> Wind:
        whole = lift.geometry_at(tuple(map(int, row["at"])))
        g = Geometry(
            *(getattr(whole, name)[AREA] for name in Geometry.__dataclass_fields__)
        )
        levels = row["air"].astype("f")
        levels[..., 0] += 925.0
        return cls.read(
            g, levels, Interpolation(row["coarse"], (TILE, TILE), TILE // 2 % STRIDE)
        )

    def expand(self, coarse: np.ndarray) -> np.ndarray:
        filled = np.zeros((*self.sampler.mask.shape, 8), "f")
        filled[..., :2] = coarse
        return self.sampler.interpolate(filled)[..., :2]

    def original(self) -> np.ndarray:
        return np.clip(
            self.expand(self.legacy) * np.array([1.852 / 3.0, -1.852 / 3.0], "f"),
            -12.0,
            12.0,
        )

    def layer(self, name: str, factor: float = 1.0) -> np.ndarray:
        if name not in LAYERS or not 0.0 < factor <= 2.0:
            raise ValueError("Invalid steering layer")
        weights = self.valid * np.array(LAYERS[name], "f")[:, None, None]
        den = weights.sum(axis=0)
        vec = (self.vectors * weights[..., None]).sum(axis=0)
        # If all selected levels are underground, use the nearest supported
        # upper level. No below-ground display extrapolation is a wind input.
        missing = den == 0.0
        for j in range(5):
            use = missing & self.valid[j]
            vec[use] = self.vectors[j][use]
            den[use] = 1.0
            missing &= ~use
        mean = np.divide(
            vec, den[..., None], out=np.zeros_like(vec), where=den[..., None] > 0.0
        )
        return capped(self.expand(mean) * factor)
