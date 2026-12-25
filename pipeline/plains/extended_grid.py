"""A 3 km North American forecast footprint aligned to the national Albers cells.

The edge is a cartographic construction in Lambert conformal coordinates.
No model files, field values or masks are inputs. The old national grid stays
intact for training, verification and historical runs. Only publication expands.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import shapely
from pyproj import Transformer

from . import national_grid as core
from .national_grid import SPACING, save, transform

LOG = logging.getLogger(__name__)
ROOT = core.ROOT / "extended"
DEFINITION = "epsg5070-3000-continental-v1"
LEFT, TOP = -2820000, 3336000
WIDTH, HEIGHT = 1805, 1077
X0, Y0 = (core.LEFT - LEFT) // SPACING, (TOP - core.TOP) // SPACING
INNER = np.s_[Y0 : Y0 + core.HEIGHT, X0 : X0 + core.WIDTH]
BOUNDS = {"west": -145.0, "east": -50.0, "north": 58.0, "south": 15.0}
WEB_WIDTH, WEB_HEIGHT = 3328, 1976
MASK_FILE = ROOT / "cells.npy"
DISPLAY = ROOT / "display.npy"
ZONE_FILE = ROOT / "timezones.npz"
ELEVATION = ROOT / "elevation.npy"
OUTLINE = ROOT / "footprint.wkb"
MANIFEST = ROOT / "geometry.json"
ETOPO = ROOT / "ETOPO_2022_v1_60s_N90W180_surface.tif"
SOURCE = (
    "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/"
    + ETOPO.name
)
FILES = (MASK_FILE, DISPLAY, ZONE_FILE, ELEVATION, OUTLINE)


def outline() -> shapely.Geometry:
    """Symmetric 5,397 by 3,177 km envelope on the site's regional map projection."""
    inverse = Transformer.from_crs(
        "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229 +units=m",
        4326,
        always_xy=True,
    )
    box = shapely.box(-2698500, -1588500, 2698500, 1588500)
    edge = shapely.get_coordinates(shapely.segmentize(box, 3000))
    poly = shapely.Polygon(np.column_stack(inverse.transform(*edge.T)))
    if not poly.is_valid or not shapely.covers(poly, core.footprint()):
        raise ValueError("Incomplete continental map footprint")
    return poly


@lru_cache(maxsize=1)
def footprint() -> shapely.Geometry:
    poly = shapely.from_wkb(OUTLINE.read_bytes())
    shapely.prepare(poly)
    return poly


@lru_cache(maxsize=2)
def grid(pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = LEFT + SPACING * (np.arange(-pad, WIDTH + pad) + 0.5)
    y = TOP - SPACING * (np.arange(-pad, HEIGHT + pad) + 0.5)
    return transform(True).transform(*np.meshgrid(x, y))


@lru_cache(maxsize=1)
def mask() -> np.ndarray:
    a = np.load(MASK_FILE, allow_pickle=False, mmap_mode="r")
    if (
        a.shape != (HEIGHT, WIDTH)
        or a.dtype != np.bool_
        or not 1700000 < a.sum() < 1940000
    ):
        raise ValueError("Invalid continental cell inventory")
    return a


@lru_cache(maxsize=1)
def indices() -> np.ndarray:
    lookup = np.full((HEIGHT, WIDTH), -1, np.int32)
    lookup[mask()] = np.arange(mask().sum(), dtype=np.int32)
    return lookup


@lru_cache(maxsize=1)
def centers() -> tuple[np.ndarray, np.ndarray]:
    return tuple(v[mask()] for v in grid())


@lru_cache(maxsize=1)
def nearest() -> np.ndarray:
    """Nearest in-domain center only for edge pixels inside the outline."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~mask(), return_distances=False, return_indices=True)


def pixel(lat: float, lon: float) -> tuple[int, int] | None:
    if not (
        BOUNDS["south"] < lat < BOUNDS["north"]
        and BOUNDS["west"] < lon < BOUNDS["east"]
    ):
        return None
    if not shapely.intersects_xy(footprint(), lon, lat):
        return None
    x, y = transform().transform(lon, lat)
    i, j = math.floor((TOP - y) / SPACING), math.floor((x - LEFT) / SPACING)
    if not (0 <= i < HEIGHT and 0 <= j < WIDTH):
        return None
    if not mask()[i, j]:
        i, j = map(int, nearest()[:, i, j])
        if (
            math.hypot(LEFT + (j + 0.5) * SPACING - x, TOP - (i + 0.5) * SPACING - y)
            > 5000
        ):
            return None
    return i, j


def cell_index(lat: float, lon: float) -> int | None:
    cell = pixel(lat, lon)
    return int(indices()[cell]) if cell is not None else None


@lru_cache(maxsize=1)
def terrain(path: Path = ELEVATION) -> np.ndarray:
    elev = np.load(path, allow_pickle=False, mmap_mode="r")
    if elev.shape != (HEIGHT, WIDTH) or elev.dtype != np.float32:
        raise ValueError("Continental terrain geometry mismatch")
    subset = elev[mask()]
    if not ((subset >= -100) & (subset < 6000)).all():
        raise ValueError("Invalid continental elevation")
    return elev


@lru_cache(maxsize=1)
def display() -> np.ndarray:
    a = np.load(DISPLAY, allow_pickle=False, mmap_mode="r")
    if (
        a.shape != (WEB_HEIGHT, WEB_WIDTH)
        or a.dtype != np.int32
        or a.min() != -1
        or a.max() >= mask().sum()
    ):
        raise ValueError("Invalid continental map index")
    return a


def raster(values: np.ndarray) -> np.ndarray:
    look = display()
    out = values[look]
    out[look < 0] = np.nan
    return out


@lru_cache(maxsize=1)
def zones() -> tuple[list[str], np.ndarray]:
    with np.load(ZONE_FILE, allow_pickle=False) as bundle:
        names, flags = bundle["keys"].tolist(), bundle["values"]
    if (
        flags.shape != (mask().sum(),)
        or flags.dtype != np.uint8
        or flags.max() >= len(names)
    ):
        raise ValueError("Invalid continental time zone table")
    return names, flags


def zone(idx: int) -> str:
    names, flags = zones()
    return names[flags[idx]]


def prepare_map() -> None:
    """Offline only. A transparent margin is required by the shared map frame."""
    ROOT.mkdir(exist_ok=True, parents=True)
    if not OUTLINE.exists():
        tmp = OUTLINE.with_suffix(".partial")
        tmp.write_bytes(shapely.to_wkb(outline()))
        tmp.replace(OUTLINE)
    if not MASK_FILE.exists():
        save(MASK_FILE, shapely.intersects_xy(footprint(), *grid()))
    m = mask()
    if m[[0, -1]].any() or m[:, [0, -1]].any() or not m[INNER][core.mask()].all():
        raise ValueError(
            "Continental grid clips the footprint or loses an existing cell"
        )
    LOG.info("Forecast grid has %d cells", m.sum())
    if not DISPLAY.exists():
        top, bottom = (
            math.asinh(math.tan(math.radians(BOUNDS[k]))) for k in ("north", "south")
        )
        lon = (
            BOUNDS["west"]
            + (np.arange(WEB_WIDTH) + 0.5)
            * (BOUNDS["east"] - BOUNDS["west"])
            / WEB_WIDTH
        )
        lat = np.degrees(
            np.arctan(
                np.sinh(
                    top + (np.arange(WEB_HEIGHT) + 0.5) * (bottom - top) / WEB_HEIGHT
                )
            )
        )
        dest = np.full((WEB_HEIGHT, WEB_WIDTH), -1, np.int32)
        for start in range(0, WEB_HEIGHT, 128):
            x, y = np.meshgrid(lon, lat[start : start + 128])
            ok = shapely.intersects_xy(footprint(), x, y)
            u, v = transform().transform(x[ok], y[ok])
            rr, cc = (
                ((TOP - v) / SPACING).astype(int),
                ((u - LEFT) / SPACING).astype(int),
            )
            i, j = nearest()[:, rr, cc]
            distance = np.hypot(
                LEFT + (j + 0.5) * SPACING - u, TOP - (i + 0.5) * SPACING - v
            )
            if (distance > 5000).any():
                raise ValueError("Continental map has a gap")
            dest[start : start + 128][ok] = indices()[i, j]
        save(DISPLAY, dest)
    LOG.info("Display has %d nontransparent pixels", (display() >= 0).sum())
    if not ZONE_FILE.exists():
        import tzfpy

        lon, lat = centers()
        keys = {}
        values = np.empty(len(lat), np.uint8)
        for i, (x, y) in enumerate(zip(lon, lat, strict=True)):
            key = tzfpy.get_tz(float(x), float(y))
            if key not in keys:
                ZoneInfo(key)
                keys[key] = len(keys)
            values[i] = keys[key]
        tmp = ZONE_FILE.with_suffix(".partial")
        with tmp.open("wb") as out:
            np.savez(out, keys=np.array(list(keys)), values=values)
        tmp.replace(ZONE_FILE)
    LOG.info("Time zone table has %d zones", len(zones()[0]))


@lru_cache(maxsize=1)
def domestic_cells() -> np.ndarray:
    """Indices of the original verification area in compact continental rows."""
    return indices()[INNER][core.mask()]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_terrain() -> None:
    """Extend USGS terrain with NOAA elevation, using zero height for ocean depths."""
    from PIL import Image
    from scipy.ndimage import map_coordinates

    if not ETOPO.is_file() or ETOPO.stat().st_size != 465969062:
        raise ValueError(
            f"Download the 60 arc-second NOAA surface elevation TIFF from {SOURCE}"
        )
    # Allow this one checked, fixed-size global DEM in the offline conversion.
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 21600 * 10800
        with Image.open(ETOPO) as image:
            dx, dy, _ = image.tag_v2[33550]
            *_, west, north, _ = image.tag_v2[33922]
            if (
                image.size != (21600, 10800)
                or image.mode != "F"
                or not np.allclose((dx, dy, west, north), (1 / 60, 1 / 60, -180, 90))
            ):
                raise ValueError("Unexpected NOAA terrain registration")
            x, y = centers()
            col, row = (x - west) / dx - 0.5, (north - y) / dy - 0.5
            x0, y0 = int(col.min()), int(row.min())
            window = image.crop((x0, y0, int(col.max()) + 2, int(row.max()) + 2))
            raw = np.asarray(window, dtype=np.float32)
            if not np.isfinite(raw).all() or raw.min() < -12000 or raw.max() > 6500:
                raise ValueError("NOAA terrain contains missing data")
            elev = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
            elev[mask()] = map_coordinates(
                np.maximum(raw, 0), (row - y0, col - x0), order=1
            )
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit
    # The 3DEP cells used in calibration remain exactly as before.
    elev[INNER][core.mask()] = core.terrain()[core.mask()]
    save(ELEVATION, elev)
    terrain.cache_clear()
    terrain()


def verify() -> str:
    """Verify immutable geometry independently of the frozen station-network weights."""
    stamp = _digest(MANIFEST)
    expected = os.environ.get("WX_PLAINS_GEOMETRY_SHA256")
    if expected and expected != stamp:
        raise ValueError("Unexpected continental map revision")
    meta = json.loads(MANIFEST.read_text())
    if (
        meta["definition"] != DEFINITION
        or meta["bounds"] != BOUNDS
        or meta["shape"] != [HEIGHT, WIDTH]
        or meta["cells"] != int(mask().sum())
        or meta["files"] != {p.name: _digest(p) for p in FILES}
        or meta["domestic"] != _digest(core.ELEVATION)
    ):
        raise ValueError("Continental map file integrity check failed")
    return stamp


def prepare() -> None:
    """Build the additional immutable geography before any publisher uses it."""
    if MANIFEST.is_file():
        LOG.info("Verified %s", verify())
        return
    prepare_map()
    prepare_terrain()
    if not np.array_equal(terrain()[INNER][core.mask()], core.terrain()[core.mask()]):
        raise ValueError("Existing domestic terrain changed")
    meta = {
        "definition": DEFINITION,
        "cells": int(mask().sum()),
        "bounds": BOUNDS,
        "shape": [HEIGHT, WIDTH],
        "source": SOURCE,
        "source_sha256": _digest(ETOPO),
        "domestic": _digest(core.ELEVATION),
        "files": {p.name: _digest(p) for p in FILES},
    }
    tmp = MANIFEST.with_suffix(".partial")
    tmp.write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(MANIFEST)
    LOG.info("Verified %s", verify())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare()
