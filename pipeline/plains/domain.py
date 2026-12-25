"""Native cell geometry for the selected FART forecast area."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

from . import extended_grid, national_grid
from .archive import ROOT, STATES
from .coverage import EXTENDED, NATIONAL

WIDTH, HEIGHT = 448, 304
BOUNDS = {"west": -104.3, "east": -88.9, "north": 43.75, "south": 35.78}
PROJECTED = extended_grid if EXTENDED else national_grid
if NATIONAL:
    WIDTH, HEIGHT = PROJECTED.WIDTH, PROJECTED.HEIGHT
    BOUNDS = PROJECTED.BOUNDS
OUTLINE = ROOT / "footprint.wkb"
ELEVATION = ROOT / "topography.tif"
ZONES = ROOT / "mountain.npy"
ELEVATION_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
SHAPE_URL = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_500k.zip"


def mercator(lat: float) -> float:
    return math.asinh(math.tan(math.radians(lat)))


def grid(pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Pixel centers, in the same north-to-south order as the map rasters."""
    if NATIONAL:
        return PROJECTED.grid(pad)
    north, south = (mercator(BOUNDS[key]) for key in ("north", "south"))
    x = (np.arange(-pad, WIDTH + pad) + 0.5) / WIDTH
    y = (np.arange(-pad, HEIGHT + pad) + 0.5) / HEIGHT
    lon = BOUNDS["west"] + x * (BOUNDS["east"] - BOUNDS["west"])
    lat = np.degrees(np.arctan(np.sinh(north + y * (south - north))))
    return tuple(np.meshgrid(lon, lat))


def pixel(lat: float, lon: float) -> tuple[int, int] | None:
    """Return a row/column index or None outside the actual footprint."""
    if NATIONAL:
        return PROJECTED.pixel(lat, lon)
    if not (BOUNDS["west"] <= lon < BOUNDS["east"] and BOUNDS["south"] < lat <= BOUNDS["north"]):
        return None
    if not shapely.intersects_xy(footprint(), lon, lat):
        return None
    x = (lon - BOUNDS["west"]) / (BOUNDS["east"] - BOUNDS["west"])
    north = mercator(BOUNDS["north"])
    y = (north - mercator(lat)) / (north - mercator(BOUNDS["south"]))
    return int(y * HEIGHT), int(x * WIDTH)


def station_pixel(lat: float, lon: float) -> tuple[int, int] | None:
    """Keep calibration and feedback at the historical station cells near coasts."""
    if EXTENDED:
        pos = national_grid.pixel(lat, lon)
        if pos is not None:
            return pos[0] + extended_grid.Y0, pos[1] + extended_grid.X0
    return pixel(lat, lon)


@lru_cache(maxsize=1)
def footprint() -> shapely.Geometry:
    if NATIONAL:
        return PROJECTED.footprint()
    geo = shapely.from_wkb(OUTLINE.read_bytes())
    shapely.prepare(geo)
    return geo


@lru_cache(maxsize=1)
def mask() -> np.ndarray:
    if NATIONAL:
        return PROJECTED.mask()
    return shapely.intersects_xy(footprint(), *grid())


def prepare_outline() -> None:
    """Offline installation step. Never download files in the web server."""
    import requests
    import shapefile

    if OUTLINE.exists():
        if not footprint().is_valid or not mask().any():
            raise ValueError("Invalid cached state outline")
        return
    path = ROOT / Path(SHAPE_URL).name
    if not path.exists():
        response = requests.get(SHAPE_URL, timeout=60)
        response.raise_for_status()
        tmp = path.with_suffix(".download.zip")
        tmp.write_bytes(response.content)
        with shapefile.Reader(str(tmp)) as reader:
            if not len(reader):
                raise ValueError("Empty census download")
        tmp.replace(path)
    with shapefile.Reader(str(path)) as reader:
        regions = {
            entry.record.STUSPS: shape(entry.shape.__geo_interface__)
            for entry in reader.iterShapeRecords()
            if entry.record.STUSPS in STATES
        }
    if set(regions) != set(STATES):
        raise ValueError("Unexpected census boundaries")
    outline = shapely.union_all(list(regions.values()))
    west, south, east, north = outline.bounds
    if not (
        west > BOUNDS["west"]
        and east < BOUNDS["east"]
        and south > BOUNDS["south"]
        and north < BOUNDS["north"]
        and outline.is_valid
    ):
        raise ValueError("Invalid coverage polygon")
    tmp = OUTLINE.with_suffix(".tmp")
    tmp.write_bytes(shapely.to_wkb(outline))
    tmp.replace(OUTLINE)


def terrain(path: Path = ELEVATION) -> np.ndarray:
    """USGS 3DEP bare-earth elevation, in meters. No weather data."""
    if EXTENDED:
        return extended_grid.terrain() if path == ELEVATION else extended_grid.terrain(path)
    if NATIONAL:
        return national_grid.terrain(path)
    from PIL import Image

    with Image.open(path) as im:
        dx, dy, _ = im.tag_v2[33550]
        *_, x0, y0, _ = im.tag_v2[33922]
        elev = np.array(im, dtype=np.float32)
    radius = 6378137.0
    extent = np.array([x0, y0, x0 + dx * WIDTH, y0 - dy * HEIGHT]) / radius
    expected = [
        math.radians(BOUNDS["west"]),
        mercator(BOUNDS["north"]),
        math.radians(BOUNDS["east"]),
        mercator(BOUNDS["south"]),
    ]
    if (
        elev.shape != (HEIGHT, WIDTH)
        or not np.allclose(extent, expected, atol=1e-6)
        or not np.all((elev[mask()] >= 0) & (elev[mask()] < 2350))
    ):
        raise ValueError("Elevation raster is not aligned with the forecast grid")
    return elev


def prepare_terrain() -> None:
    import requests

    if not ELEVATION.exists():
        params = {
            "bbox": ",".join(str(BOUNDS[i]) for i in ("west", "south", "east", "north")),
            "bboxSR": 4326,
            "size": f"{WIDTH},{HEIGHT}",
            "imageSR": 3857,
            "format": "tiff",
            "pixelType": "F32",
            "noData": -9999,
            "interpolation": "RSP_BilinearInterpolation",
            "adjustAspectRatio": "false",
            "f": "image",
        }
        r = requests.get(ELEVATION_URL + "/exportImage", params=params, timeout=120)
        r.raise_for_status()
        tmp = ELEVATION.with_suffix(".download.tif")
        tmp.write_bytes(r.content)
        terrain(tmp)
        tmp.replace(ELEVATION)
    terrain()


def prepare_zones() -> None:
    """Precompute time zone identifiers for the web worker without its own GIS runtime."""
    import tzfpy

    x, y = (f[mask()] for f in grid())
    zones = np.array([tzfpy.get_tz(float(a), float(b)) for a, b in zip(x, y, strict=True)])
    if not np.isin(zones, ["America/Denver", "America/Chicago"]).all():
        raise ValueError("Unexpected time zone in Plains grid")
    tmp = ZONES.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, zones == "America/Denver", allow_pickle=False)
    tmp.replace(ZONES)
    mountain.cache_clear()


@lru_cache(maxsize=1)
def mountain() -> np.ndarray:
    flags = np.load(ZONES, allow_pickle=False)
    if flags.shape != (int(mask().sum()),) or flags.dtype != np.bool_:
        raise ValueError("Misaligned time zone lookup")
    return flags


def zone(idx: int) -> str:
    if NATIONAL:
        return PROJECTED.zone(idx)
    return "America/Denver" if mountain()[idx] else "America/Chicago"


if __name__ == "__main__":
    if NATIONAL:
        PROJECTED.prepare()
        raise SystemExit(0)
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "active").is_symlink() and not (OUTLINE.exists() and ELEVATION.exists()):
        raise RuntimeError("Restore the exact geographic inputs recorded in the active release")
    prepare_outline()
    prepare_terrain()
    prepare_zones()
