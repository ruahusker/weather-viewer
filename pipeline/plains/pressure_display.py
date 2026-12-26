"""Map-only pressure estimates where a plotted surface intersects terrain.

FART projects its own atmospheric anchors over the entire forecast grid.
Behind the terrain mask those anchors are spatial extrapolations. Show their
continuation only on the requested charts, never in physical grid products.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .grids import Reader, pack, unpack
from .products import LEVELS, direction, rh

PRESSURES = (925, 850)
FIELDS = {
    f"{name}_{level}mb": level
    for level in PRESSURES
    for name in ("temp", "gh", "wind", "rh")
}
FIELDS["dewpoint_850mb"] = 850


def marker(folder: Path, h: int) -> Path:
    """Per-hour availability lets a restored or older map keep its true status."""
    return folder / f".pressure-display-v1-f{h:02d}"


def chart_values(key: str, anchors: np.ndarray) -> np.ndarray:
    """Use the same physical conversions and storage precision as the visible layer."""
    if key.removesuffix("_dir") not in FIELDS or anchors.ndim != 2 or anchors.shape[1] != 5:
        raise ValueError("Unknown pressure chart or column shape")
    t, td, u, v, z = anchors.T
    if key.endswith("_dir"):
        values = direction(u, v)
    elif key.startswith("gh_"):
        values = z
    elif key.startswith("temp_"):
        values = t * 1.8 + 32
    elif key.startswith("dewpoint_"):
        values = np.minimum(t, td) * 1.8 + 32
    elif key.startswith("rh_"):
        values = rh(t, np.minimum(t, td))
    else:
        values = np.hypot(u, v)
    return unpack(key, pack(key, values))


class PressureDisplay:
    """Supply sparse chart values after the physical grids have been written."""

    def __init__(self, layers: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        self.layers = layers

    @classmethod
    def from_forecast(cls, ground: np.ndarray, upper: np.ndarray) -> PressureDisplay:
        """Select only cells masked by the native pressure-to-terrain comparison."""
        layers = {}
        for level in PRESSURES:
            layer = upper[:, LEVELS.index(level)]
            rows = np.flatnonzero(layer[:, 4] <= ground[:, 5])
            layers[level] = (rows, layer[rows])
        return cls(layers)

    def fill(self, key: str, values: np.ndarray) -> np.ndarray:
        level = FIELDS.get(key.removesuffix("_dir"))
        if level is None:
            return values
        rows, anchors = self.layers[level]
        if not len(rows):
            return values
        # Never overwrite a physical value. A gap for any other reason stays a gap.
        missing = np.isnan(values[rows])
        replacement = chart_values(key, anchors)
        take = missing & np.isfinite(replacement)
        out = values.copy()
        out[rows[take]] = replacement[take]
        return out


def estimate(reader: Reader, h: int, key: str, idx: int) -> dict | None:
    """Read a chart estimate only if the corresponding chart has been published."""
    if key not in FIELDS or not marker(reader.folder, h).is_file():
        return None
    from .profiles import pressure_anchors

    ground, upper, _ = pressure_anchors(reader, idx, h, h + 1)
    level = FIELDS[key]
    layer = upper[:, LEVELS.index(level)]
    if not np.isfinite(layer).all() or layer[0, 4] > ground[0, 5] + 0.01:
        return None
    x, y = reader.centers()
    value = float(chart_values(key, layer)[0])
    if not np.isfinite(value):
        return None
    result = dict(
        value=round(value, 3), source="plains", below_ground=True, estimated=True,
        level_mb=level, grid_lat=round(float(y[idx]), 5), grid_lon=round(float(x[idx]), 5),
        elevation_m=round(float(ground[0, 5])), pressure_mb=round(float(ground[0, 0]), 1),
        depth_below_ground_m=max(0, round(float(ground[0, 5] - layer[0, 4]))),
    )
    if key.startswith("wind_") and value >= 1:
        angle = float(chart_values(key + "_dir", layer)[0])
        if np.isfinite(angle):
            result["direction_deg"] = round(angle) % 360
    return result
