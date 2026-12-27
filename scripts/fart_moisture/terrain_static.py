"""Build topographic descriptors on the same projected cells as the FART maps.

Coastal distance uses the sign of the original NOAA DEM, before water depths
are replaced with zeros in FART. Only below-sea-level areas connected to
the outer ocean count. Land below sea level and borders are not coastlines.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from pipeline.plains import extended_grid as grid
from pipeline.plains.spatial_downscale import compute_terrain_descriptors
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
ETOPO_SHA = "9d27d4b8ea8e76977e2988bca667d7c8fa68b927355feffcddd6b4875a7fd08e"
GEOMETRY_SHA = "9ee7f678d95c1f53e6407c341e0d7de2c52f62d8970377a9a3bda94fd37cec9d"
CHANNELS = ("tpi_6km", "tpi_24km", "rough_9km", "slope_x", "slope_y", "coast_km")


def open_sea(topography: np.ndarray) -> np.ndarray:
    """Keep marine components and exclude isolated below-sea-level basins."""
    if topography.ndim != 2 or not np.isfinite(topography).all():
        raise ValueError("Missing elevation")
    groups, _ = label(topography < 0)
    edge = np.unique(np.r_[groups[0], groups[-1], groups[:, 0], groups[:, -1]])
    wet = np.isin(groups, edge[edge > 0])
    if not wet.any() or wet.all():
        raise ValueError("Missing land or ocean")
    return wet


def coast() -> np.ndarray:
    if sha(grid.ETOPO) != ETOPO_SHA:
        raise ValueError("Unexpected DEM")
    # A padded rectangle prevents the edge of the forecast footprint from
    # being interpreted as open water. Distances above 400 km are censored.
    pad = 136
    lon, lat = grid.grid(pad)
    previous = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 21600 * 10800
        with Image.open(grid.ETOPO) as im:
            dx, dy, _ = im.tag_v2[33550]
            *_, west, north, _ = im.tag_v2[33922]
            if im.size != (21600, 10800) or not np.allclose(
                (dx, dy, west, north), (1 / 60, 1 / 60, -180, 90)
            ):
                raise ValueError("Unsupported latitude and longitude registration")
            col, row = (lon - west) / dx - 0.5, (north - lat) / dy - 0.5
            left, top = int(col.min()), int(row.min())
            crop = im.crop((left, top, int(col.max()) + 2, int(row.max()) + 2))
            raw = np.asarray(crop, dtype=np.float32)
            if not np.isfinite(raw).all() or raw.min() < -12000 or raw.max() > 6500:
                raise ValueError("Bad DEM cell")
            z = map_coordinates(raw, (row - top, col - left), order=1)
    finally:
        Image.MAX_IMAGE_PIXELS = previous
    distance = distance_transform_edt(~open_sea(z)) * grid.SPACING / 1000
    return np.clip(distance[pad:-pad, pad:-pad], 0, 400).astype(np.float32)


def coordinates(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Register longitude/latitude once. Fail on unsupported locations."""
    if (
        lons.shape != lats.shape
        or not np.isfinite(lons).all()
        or not np.isfinite(lats).all()
    ):
        raise ValueError("Invalid longitude or latitude")
    x, y = grid.transform().transform(lons.astype(float), lats.astype(float))
    r = np.floor((grid.TOP - y) / grid.SPACING).astype(int)
    c = np.floor((x - grid.LEFT) / grid.SPACING).astype(int)
    if np.any((r < 0) | (c < 0) | (r >= grid.HEIGHT) | (c >= grid.WIDTH)):
        raise ValueError("Position outside map")
    if not grid.mask()[r, c].all():
        raise ValueError("No terrain for this location")
    return r, c


def sample(
    features: np.ndarray, lons: np.ndarray, lats: np.ndarray
) -> dict[str, np.ndarray]:
    if (
        features.shape != (grid.HEIGHT, grid.WIDTH, len(CHANNELS))
        or features.dtype != np.float32
    ):
        raise ValueError("Unexpected terrain feature raster")
    r, c = coordinates(lons, lats)
    return dict(zip(CHANNELS, features[r, c].T, strict=True))


def build(root: Path) -> None:
    root.mkdir(exist_ok=True, parents=True)
    path = root / "terrain.npy"
    if path.exists() or sha(grid.MANIFEST) != GEOMETRY_SHA:
        raise ValueError("Existing file or unsupported footprint")
    geo = json.loads(grid.MANIFEST.read_bytes())
    for f in (grid.MASK_FILE, grid.ELEVATION):
        if sha(f) != geo["files"][f.name]:
            raise ValueError(f"Unexpected {f.name}")
    active = grid.mask()
    elev = grid.terrain()
    near = distance_transform_edt(~active, return_distances=False, return_indices=True)
    fields = compute_terrain_descriptors(elev[tuple(near)], float(grid.SPACING))
    fields["coast_km"] = coast()
    values = np.stack([fields[k] for k in CHANNELS], axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Invalid terrain feature")
    checks = {}
    for place, lat, lon in [
        ("Omaha", 41.26, -95.94),
        ("Miami", 25.77, -80.18),
        ("Denver", 39.74, -104.99),
        ("Death Valley", 36.23, -116.78),
        ("Atlantic", 32, -73),
        ("Pacific", 42, -125),
    ]:
        r, c = coordinates(np.array([lon]), np.array([lat]))
        assert (int(r[0]), int(c[0])) == grid.pixel(lat, lon)
        checks[place] = [
            int(r[0]),
            int(c[0]),
            float(elev[r, c][0]),
            float(values[r, c, -1][0]),
        ]
    if (
        min(checks[s][-1] for s in ("Denver", "Omaha", "Death Valley")) < 100
        or checks["Miami"][-1] > 20
        or max(checks[s][-1] for s in ("Pacific", "Atlantic")) > 0
    ):
        raise ValueError(f"Coast distance check failed {checks}")
    for start in range(0, grid.HEIGHT, 50):
        ix = np.s_[start : start + 50, :]
        rows, cols = np.nonzero(active[ix])
        rows += start
        x = grid.LEFT + grid.SPACING * (cols + 0.5)
        y = grid.TOP - grid.SPACING * (rows + 0.5)
        lons, lats = grid.transform(True).transform(x, y)
        r, c = coordinates(lons.astype("f"), lats.astype("f"))
        if not np.array_equal(r, rows) or not np.array_equal(c, cols):
            raise ValueError("Cell registration failure")
    np.save(path, values, allow_pickle=False)
    meta = {
        "geometry": GEOMETRY_SHA,
        "dem": ETOPO_SHA,
        "sha256": sha(path),
        "fields": CHANNELS,
        "checks": checks,
        "cells_checked": int(active.sum()),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    LOG.info("%s", meta)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
