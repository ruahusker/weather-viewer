"""Three-kilometre CONUS forecast grid and its Web Mercator presentation.

The native grid is NAD83 / Conus Albers (EPSG 5070), in metres. Only the map
image and browser hover raster are reprojected. Numerical values, verification,
columns, elevation and local updates all use the same native cell indices.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from .coverage import BASE, LOWER_48

LOG = logging.getLogger(__name__)
ROOT = BASE / "conus"
SPACING = 3000
LEFT, TOP = -2361000, 3177000
WIDTH, HEIGHT = 1541, 971
EXTENT = (LEFT, TOP - HEIGHT * SPACING, LEFT + WIDTH * SPACING, TOP)
BOUNDS = {"west": -125.2, "east": -66.7, "north": 49.6, "south": 24.1}
WEB_WIDTH, WEB_HEIGHT = 2048, 1136
DEFINITION = "epsg5070-3000-v1"
MASK_FILE = ROOT / "cells.npy"
DISPLAY = ROOT / "display.npy"
ZONE_FILE = ROOT / "timezones.npz"
OUTLINE = ROOT / "footprint.wkb"
ELEVATION = ROOT / "topography.tif"


@lru_cache(maxsize=2)
def transform(inverse: bool = False) -> Transformer:
    return Transformer.from_crs(*((5070, 4326) if inverse else (4326, 5070)), always_xy=True)


@lru_cache(maxsize=1)
def footprint() -> shapely.Geometry:
    geo = shapely.from_wkb(OUTLINE.read_bytes())
    shapely.prepare(geo)
    return geo


@lru_cache(maxsize=2)
def grid(pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
    x = LEFT + SPACING * (np.arange(-pad, WIDTH + pad) + 0.5)
    y = TOP - SPACING * (np.arange(-pad, HEIGHT + pad) + 0.5)
    return transform(True).transform(*np.meshgrid(x, y))


@lru_cache(maxsize=1)
def mask() -> np.ndarray:
    if MASK_FILE.is_file():
        out = np.load(MASK_FILE, allow_pickle=False, mmap_mode="r")
    else:
        out = shapely.intersects_xy(footprint(), *grid())
    if out.shape != (HEIGHT, WIDTH) or out.dtype != np.bool_ or not 860000 < out.sum() < 880000:
        raise ValueError("Invalid national cell inventory")
    return out


@lru_cache(maxsize=1)
def indices() -> np.ndarray:
    lut = np.full((HEIGHT, WIDTH), -1, np.int32)
    lut[mask()] = np.arange(mask().sum(), dtype=np.int32)
    return lut


@lru_cache(maxsize=1)
def centers() -> tuple[np.ndarray, np.ndarray]:
    return tuple(v[mask()] for v in grid())


@lru_cache(maxsize=1)
def closest() -> np.ndarray:
    """Use the nearest in-area center for a shoreline or state boundary query."""
    from scipy.ndimage import distance_transform_edt

    rc = distance_transform_edt(~mask(), return_distances=False, return_indices=True)
    return indices()[tuple(rc)]


def pixel(lat: float, lon: float) -> tuple[int, int] | None:
    if not (-125.2 < lon < -66.7 and 24.1 < lat < 49.6) or not shapely.intersects_xy(footprint(), lon, lat):
        return None
    x, y = transform().transform(lon, lat)
    row, col = math.floor((TOP - y) / SPACING), math.floor((x - LEFT) / SPACING)
    if not (0 <= row < HEIGHT and 0 <= col < WIDTH):
        return None
    if not mask()[row, col]:
        j = int(closest()[row, col])
        row, col = map(int, rc_flat()[j])
        # Do not attribute a distant mainland value to an isolated island.
        if math.hypot(LEFT + (col + 0.5) * SPACING - x, TOP - (row + 0.5) * SPACING - y) > 5000:
            return None
    return row, col


@lru_cache(maxsize=1)
def rc_flat() -> np.ndarray:
    return np.argwhere(mask()).astype(np.int32)


def cell_index(lat: float, lon: float) -> int | None:
    pos = pixel(lat, lon)
    return int(indices()[pos]) if pos is not None else None


@lru_cache(maxsize=4)
def _site_ids(rows: tuple, in_state: bool) -> np.ndarray:
    primary, halo = [], []
    for i, (country, state, lat, lon) in enumerate(rows):
        if country == "US" and state in LOWER_48 and pixel(lat, lon) is not None:
            primary.append(i)
        elif not in_state:
            halo.append(i)
    return np.array(primary + halo, dtype=np.int64)


def site_ids(sites: list[dict], in_state: bool) -> np.ndarray:
    """Validation uses in-area stations. Edge interpolation can also see the input halo."""
    return _site_ids(
        tuple((s["country"], s.get("state"), s["lat"], s["lon"]) for s in sites),
        in_state,
    ).copy()


def terrain(path: Path = ELEVATION) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        dx, dy, _ = image.tag_v2[33550]
        *_, x0, y0, _ = image.tag_v2[33922]
        elev = np.array(image, dtype=np.float32)
    if elev.shape != (HEIGHT, WIDTH) or not np.allclose(
        [dx, dy, x0, y0], [SPACING, SPACING, LEFT, TOP], rtol=0, atol=0.01
    ):
        raise ValueError("USGS elevation and national cells disagree")
    used = elev[mask()]
    if not ((used >= -100) & (used <= 4500)).all() or used.max() < 3500:
        raise ValueError("Missing or invalid national terrain")
    elev[~mask()] = np.nan
    return elev


def save(path: Path, a: np.ndarray) -> None:
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, a, allow_pickle=False)
    tmp.replace(path)


def prepare_display() -> None:
    """Map each Web Mercator pixel center directly to a valid native cell."""
    a, b = (math.asinh(math.tan(math.radians(BOUNDS[k]))) for k in ("north", "south"))
    lon = BOUNDS["west"] + (np.arange(WEB_WIDTH) + 0.5) * (BOUNDS["east"] - BOUNDS["west"]) / WEB_WIDTH
    lat = np.degrees(np.arctan(np.sinh(a + (np.arange(WEB_HEIGHT) + 0.5) * (b - a) / WEB_HEIGHT)))
    out = np.full((WEB_HEIGHT, WEB_WIDTH), -1, np.int32)
    for start in range(0, WEB_HEIGHT, 128):
        x, y = np.meshgrid(lon, lat[start : start + 128])
        ok = shapely.intersects_xy(footprint(), x, y)
        u, v = transform().transform(x[ok], y[ok])
        rows = ((TOP - v) / SPACING).astype(int)
        cols = ((u - LEFT) / SPACING).astype(int)
        mapped = closest()[rows, cols]
        native = rc_flat()[mapped]
        delta = np.hypot(
            LEFT + (native[:, 1] + 0.5) * SPACING - u,
            TOP - (native[:, 0] + 0.5) * SPACING - v,
        )
        out[start : start + 128][ok] = np.where(delta <= 5000, mapped, -1)
    save(DISPLAY, out)


@lru_cache(maxsize=1)
def display() -> np.ndarray:
    table = np.load(DISPLAY, allow_pickle=False, mmap_mode="r")
    if (
        table.shape != (WEB_HEIGHT, WEB_WIDTH)
        or table.dtype != np.int32
        or table.min() != -1
        or table.max() >= mask().sum()
    ):
        raise ValueError("Invalid national map index")
    return table


def raster(values: np.ndarray) -> np.ndarray:
    look = display()
    out = values[look]
    out[look < 0] = np.nan
    return out


def prepare_zones() -> None:
    import tzfpy

    lon, lat = centers()
    keys = {}
    values = np.empty(len(lat), np.uint8)
    for i, (x, y) in enumerate(zip(lon, lat, strict=True)):
        key = tzfpy.get_tz(float(x), float(y))
        if not key:
            raise ValueError("No time zone at national cell")
        values[i] = keys.setdefault(key, len(keys))
    tmp = ZONE_FILE.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, keys=np.array(list(keys)), values=values)
    tmp.replace(ZONE_FILE)
    LOG.info("%s time zones", len(keys))


@lru_cache(maxsize=1)
def zones() -> tuple[list[str], np.ndarray]:
    with np.load(ZONE_FILE, allow_pickle=False) as src:
        keys, flags = src["keys"].tolist(), src["values"]
    if flags.shape != (mask().sum(),) or flags.dtype != np.uint8 or flags.max() >= len(keys):
        raise ValueError("Bad national time zone table")
    return keys, flags


def zone(idx: int) -> str:
    names, look = zones()
    return names[look[idx]]


def prepare() -> None:
    import requests
    import shapefile
    from shapely.geometry import shape

    from .domain import ELEVATION_URL, SHAPE_URL

    ROOT.mkdir(exist_ok=True, parents=True)
    if not OUTLINE.is_file():
        path = BASE / Path(SHAPE_URL).name
        if not path.exists():
            r = requests.get(SHAPE_URL, timeout=90)
            r.raise_for_status()
            path.write_bytes(r.content)
        with shapefile.Reader(str(path)) as db:
            states = {
                rec.record.STUSPS: shape(rec.shape.__geo_interface__)
                for rec in db.iterShapeRecords()
                if rec.record.STUSPS in LOWER_48
            }
        if set(states) != set(LOWER_48):
            raise ValueError("Not all 48 states and DC are present")
        OUTLINE.write_bytes(shapely.to_wkb(shapely.union_all(list(states.values()))))
    if not MASK_FILE.exists():
        save(MASK_FILE, mask())
    if not ELEVATION.exists():
        params = {
            "bbox": ",".join(map(str, EXTENT)),
            "bboxSR": 5070,
            "size": f"{WIDTH},{HEIGHT}",
            "imageSR": 5070,
            "format": "tiff",
            "pixelType": "F32",
            "noData": -9999,
            "interpolation": "RSP_BilinearInterpolation",
            "adjustAspectRatio": "false",
            "f": "image",
        }
        response = requests.get(ELEVATION_URL + "/exportImage", params=params, timeout=150)
        response.raise_for_status()
        tmp = ELEVATION.with_suffix(".part")
        tmp.write_bytes(response.content)
        terrain(tmp)
        tmp.replace(ELEVATION)
    terrain()
    if not DISPLAY.exists():
        prepare_display()
    LOG.info("Native cells %d, display pixels %d", mask().sum(), (display() >= 0).sum())
    if not ZONE_FILE.exists():
        prepare_zones()
    zones()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare()
