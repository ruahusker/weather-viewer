"""Read native forecast cells before masking, color quantization or vector drawing."""
from __future__ import annotations

import fcntl
import hashlib
import math
import os
import zipfile
from functools import lru_cache
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np

from pipeline.config import WIND_FILL_GAMMA

# Each uvicorn worker has one decoder. Panning across a field reuses the
# decoded arrays. Include the input identity so a completed subset replaces
# any previously cached, partial file.
_LIMIT = 96 * 1024**2
_cache: OrderedDict[tuple, tuple[dict, int]] = OrderedDict()
_lock = threading.Lock()
_SHARED_DIR = Path("/dev/shm") / f"wx-points-{os.getuid()}"
_REVISION = Path(__file__).stat().st_mtime_ns


def _shared_decode(key: tuple, build: Callable) -> dict | None:
    """Share warm probes across API workers. Four bounded slots in Linux tmpfs.

    A lock covers both decoding and reading so simultaneous first probes do
    the work once. A collision replaces a slot, never a different grid's data.
    """
    digest = hashlib.sha256(repr((_REVISION, key)).encode()).hexdigest()
    slot = int(digest[0], 16) % 4
    try:
        _SHARED_DIR.mkdir(mode=0o700, exist_ok=True)
        stat = _SHARED_DIR.lstat()
        if stat.st_uid != os.getuid() or stat.st_mode & 0o077 or _SHARED_DIR.is_symlink():
            return build()
        fd = os.open(_SHARED_DIR / f"{slot}.npz", os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return build()

    with os.fdopen(fd, "r+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            with np.load(handle, allow_pickle=False) as saved:
                if saved["key"].item() == digest:
                    field = {name: saved[name] for name in saved.files if name != "key"}
                    if "u" in field:
                        field.setdefault("rotation", None)
                    return field
        except (ValueError, OSError, EOFError, KeyError, zipfile.BadZipFile):
            pass  # Empty slot or a worker stopped during publication.

        field = build()
        if field is not None:
            arrays = {k: field[k] for k in ("lat", "lon", "data", "u", "v", "rotation", "start_step")
                      if field.get(k) is not None}
            if sum(np.asarray(a).nbytes for a in arrays.values()) <= _LIMIT:
                try:
                    handle.seek(0)
                    handle.truncate()
                    np.savez(handle, key=digest, **arrays)
                    handle.flush()
                except OSError:
                    pass  # Local reads still work under tmpfs pressure.
        return field


@lru_cache(maxsize=1)
def _archived_image(path: Path, mtime_ns: int, size: int):
    """Keep one decoded archive per worker, invalidating on atomic replacement."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGBA")


def archived_pixel(path: Path, x: float, y: float) -> tuple[int, int, int, int]:
    """Sample a previously rendered image in normalized Mercator coordinates."""
    stat = path.stat()
    image = _archived_image(path, stat.st_mtime_ns, stat.st_size)
    return image.getpixel((min(image.width - 1, int(x * image.width)),
                           min(image.height - 1, int(y * image.height))))


def _index(latitudes: np.ndarray, longitudes: np.ndarray, lat: float, lon: float) -> tuple[int, int] | None:
    """Find a nearby native cell without snapping outside-domain probes to an edge."""
    if latitudes.ndim == 1:
        dy = np.abs(latitudes - lat)
        dx = np.abs((longitudes - lon + 180) % 360 - 180)
        y, x = int(dy.argmin()), int(dx.argmin())
        if (dy[y] > abs(float(latitudes[1] - latitudes[0])) * .501 or
                dx[x] > abs(float(longitudes[1] - longitudes[0])) * .501):
            return None
        return y, x

    # Find the neighborhood on a coarse mesh, then refine at native spacing.
    # Longitude is scaled by cos(latitude) to compare ground distances.
    rows, cols = latitudes.shape
    cosine = math.cos(math.radians(lat))

    def offsets(ys: slice, xs: slice) -> tuple[np.ndarray, np.ndarray]:
        return ((latitudes[ys, xs] - lat),
                ((longitudes[ys, xs] - lon + 180) % 360 - 180) * cosine)

    def nearest(dy: np.ndarray, dx: np.ndarray) -> tuple[int, int]:
        return np.unravel_index(np.argmin(dy * dy + dx * dx), dy.shape)

    stride = 16
    y, x = nearest(*offsets(slice(None, None, stride), slice(None, None, stride)))
    y0, x0 = max(0, (y - 1) * stride), max(0, (x - 1) * stride)
    dy, dx = offsets(slice(y0, (y + 1) * stride + 1), slice(x0, (x + 1) * stride + 1))
    iy, ix = nearest(dy, dx)
    y, x = int(y0 + iy), int(x0 + ix)
    if y in (0, rows - 1) or x in (0, cols - 1):
        # Project the displacement onto each local grid axis. A half cell
        # beyond the last center is the outer boundary of the model.
        neighbors = []
        if y in (0, rows - 1):
            neighbors.append((iy + (1 if y == 0 else -1), ix))
        if x in (0, cols - 1):
            neighbors.append((iy, ix + (1 if x == 0 else -1)))
        for yy, xx in neighbors:
            a, b = dy[yy, xx] - dy[iy, ix], dx[yy, xx] - dx[iy, ix]
            if abs(a * dy[iy, ix] + b * dx[iy, ix]) > .501 * (a*a + b*b):
                return None
    return y, x


def _decode(path: Path, param: str, hour: int, model: str, find: Callable) -> dict | None:
    """Use the same fields, dependencies and unit conversion as model rendering."""
    if model == "nbm":
        from pipeline.models.nbm import decode
        return decode(path, param, hour)

    from pipeline import aigfs_snow, ecmwf_snow, gfs_snow
    from pipeline.models import aigfs, aifs, ecmwf
    from pipeline.processor import BARB_COMPONENTS, DERIVED_PARAMS, FieldProcessor, SNOW_PRODUCTS

    previous = None
    lookback = None
    if param == "precip" and model in ("hrrr", "rap", "nam3km") and hour > 0:
        previous = find(hour - 1)
        if previous is None and hour > 1:
            return None
    profile_sources = {
        "aigfs": (aigfs.snow_lookback, aigfs_snow.PRODUCTS),
        "aifs": (aifs.snow_lookback, ecmwf_snow.PRODUCTS),
        "ecmwf": (ecmwf.snow_lookback, ecmwf_snow.PRODUCTS),
        "gfs": (gfs_snow.lookback, gfs_snow.PRODUCTS),
    }
    if model in profile_sources and param in profile_sources[model][1]:
        hours, periods = profile_sources[model]
        lookback = {h: f for h in hours(hour, periods[param]) if (f := find(h))}
    elif param in SNOW_PRODUCTS:
        start = hour - SNOW_PRODUCTS[param]["hours"]
        needed = {start}
        if SNOW_PRODUCTS[param]["method"] == "kuchera":
            needed.update(range(max(1, start + 1), hour))
        if model == "nam3km":
            needed.update(h for h in range(max(1, start - 3), hour) if h % 3 == 0)
        lookback = {h: f for h in needed if h > 0 and (f := find(h))}
    # Full HRRR rendering prefers surface CAPE and CIN for these two proxies.
    requested = [param]
    if param in ("stp", "scp") and model != "nam3km":
        requested += ["cape", "cin"]
    fields = FieldProcessor().process_for_render(path, requested, hour, previous, lookback)
    if param not in fields:
        return None
    field = fields[param]
    if param in SNOW_PRODUCTS:
        field["start_step"] = max(0, hour - SNOW_PRODUCTS[param]["hours"])
    if param in WIND_FILL_GAMMA:
        components = BARB_COMPONENTS.get(param) or DERIVED_PARAMS.get(param)
        if components and all(c in fields for c in components):
            u, v = (fields[c] for c in components)
            if u["data"].shape == v["data"].shape == field["data"].shape:
                field = {**field, "u": u["data"], "v": v["data"], "rotation": u.get("wind_rotation")}
    return field


def sample(model: str, hour: int, param: str, lat: float, lon: float, find: Callable) -> dict | None:
    """Return a numeric value, coordinates and wind direction at the nearest grid point."""
    path = find(hour)
    if path is None:
        return None
    stat = path.stat()
    key = path, stat.st_mtime_ns, stat.st_size, param, model, hour
    with _lock:
        if key in _cache:
            field, _ = _cache[key]
            _cache.move_to_end(key)
        else:
            field = _shared_decode(key, lambda: _decode(path, param, hour, model, find))
            if field is None:
                return None
            size = sum(a.nbytes for a in field.values() if isinstance(a, np.ndarray))
            if size <= _LIMIT:
                while sum(entry[1] for entry in _cache.values()) + size > _LIMIT:
                    _cache.popitem(last=False)
                _cache[key] = field, size

    lats, lons = field["lat"], field["lon"]
    idx = _index(lats, lons, lat, lon)
    if idx is None:
        return None
    value = float(field["data"][idx])
    if not math.isfinite(value):
        return None
    cell_lat = float(lats[idx] if lats.ndim == 2 else lats[idx[0]])
    cell_lon = float(lons[idx] if lons.ndim == 2 else lons[idx[1]])
    result = {"value": round(value, 3), "grid_lat": round(cell_lat, 5),
              "grid_lon": round((cell_lon + 180) % 360 - 180, 5), "source": "grib"}
    if param in ("precip", "precip_6h", "precip_12h", "snowfall", "snow10_12hr",
                 "snow_10to1_6hr", "snow_10to1_12hr", "kuchera_6hr", "kuchera_12hr") and field.get("start_step") is not None:
        result["period_hours"] = hour - int(field["start_step"])
    if param.startswith("eps_"):
        result["period_hours"] = 24
    if "u" in field:
        u, v = float(field["u"][idx]), float(field["v"][idx])
        if math.isfinite(u) and math.isfinite(v) and math.hypot(u, v) >= 1 and value >= 1:
            angle = 270 - math.degrees(math.atan2(v, u))
            if field["rotation"] is not None:
                meridian, cone = field["rotation"]
                angle += cone * ((cell_lon - meridian + 180) % 360 - 180)
            result["direction_deg"] = round(angle) % 360
    return result
