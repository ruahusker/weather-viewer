"""Hourly Kuchera snowfall using the NWS Forecast Operations Guide method.

Use the warmest air from the 2 m screen to 500 hPa and the model's one-hour
snowfall water equivalent. Both regional models publish 25 hPa temperatures.
"""
from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path
import re
from typing import Iterable

import eccodes
import numpy as np

from .raster import publish

logger = logging.getLogger(__name__)
LEVELS = tuple(range(500, 1001, 25))
PRODUCTS = {"kuchera_6hr": 6, "kuchera_12hr": 12}
WATER = {"hrrr": 13, "rrfs": 50}  # GRIB2 table 4.2-0-1, WEASD and TSNOWP


def snow_ratio(maximum_k: np.ndarray) -> np.ndarray:
    """NWS Kuchera SLR. Warm enough profiles cannot yield negative snowfall."""
    delta = 271.16 - maximum_k
    return np.maximum(0.0, 12.0 + np.where(delta < 0, 2.0 * delta, delta))


def hourly_snow(t2_k: np.ndarray, surface_pa: np.ndarray, water_mm: np.ndarray,
                profile: Iterable[tuple[int, np.ndarray]]) -> np.ndarray:
    """Return inches. Ignore subterranean values, retain missing in-air data."""
    warmest = np.where(np.isfinite(surface_pa) & (surface_pa >= 50000), t2_k, np.nan)
    for level, temp in profile:
        np.maximum(warmest, temp, out=warmest, where=surface_pa >= level * 100)
    inches = np.maximum(water_mm, 0) * (snow_ratio(warmest) / 25.4)
    return np.where(water_mm == 0, 0, inches)


def identity(path: Path) -> tuple[str, str] | None:
    """Read the model and initialization from a canonical local subset path."""
    match = re.search(r'hrrr\.t(\d{2})z\.wrfsfcf\d+\.grib2$', path.name)
    if match and re.fullmatch(r'\d{8}', path.parent.name):
        return "hrrr", path.parent.name + match[1]
    match = re.fullmatch(r'rrfs_(\d{8})_(\d{2})_f\d+\.grib2', path.name)
    if match:
        return "rrfs", match[1] + match[2]
    return None


def increment_path(directory: Path, model: str, run: str, hour: int) -> Path:
    """Use the GRIB retention naming convention so the same runs expire together."""
    return directory / f"{model}_{run[:8]}_{run[8:]}_f{hour:03d}.kuchera-v1.npz"


def _field_key(gid: int, model: str, hour: int) -> str | int | None:
    get = eccodes.codes_get
    category = get(gid, "parameterCategory")
    if category not in (0, 1, 3) or get(gid, "discipline") != 0:
        return None
    number = get(gid, "parameterNumber")
    kind = get(gid, "typeOfLevel")
    if category == 1 and number == WATER[model] and kind == "surface":
        if get(gid, "stepType") == "accum" and get(gid, "startStep") == hour - 1:
            return "water"
    if number or get(gid, "stepType") != "instant":
        return None
    if category == 3 and kind == "surface":
        return "pressure"
    if category == 0:
        level = get(gid, "level")
        if kind == "heightAboveGround" and level == 2:
            return "t2"
        if kind == "isobaricInhPa" and level in LEVELS:
            return level
    return None


def build_increment(paths: list[Path], model: str, run: str, hour: int) -> np.ndarray | None:
    """Index selected records first, then stream the temperature levels one at a time."""
    from .processor import _extract_field

    records = {}
    grid = None
    for path in paths:
        with path.open("rb") as stream:
            while (gid := eccodes.codes_grib_new_from_file(stream)) is not None:
                try:
                    key = _field_key(gid, model, hour)
                    if key is None or key in records:
                        continue
                    get = eccodes.codes_get
                    geometry = get(gid, "md5GridSection")
                    if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:])*100
                            or get(gid, "endStep") != hour or grid not in (None, geometry)):
                        raise ValueError("Inconsistent Kuchera source grid or time")
                    grid = geometry
                    records[key] = path, eccodes.codes_get_message_offset(gid)
                finally:
                    eccodes.codes_release(gid)

    missing = {"pressure", "t2", "water", *LEVELS} - records.keys()
    if missing:
        logger.warning("Incomplete Kuchera inputs for %s %s F%02d: %s", model, run, hour, missing)
        return None

    def read(key: str | int) -> np.ndarray:
        path, offset = records[key]
        with path.open("rb") as stream:
            stream.seek(offset)
            gid = eccodes.codes_grib_new_from_file(stream)
            try:
                return _extract_field(gid).values
            finally:
                eccodes.codes_release(gid)

    data = hourly_snow(read("t2"), read("pressure"), read("water"), ((p, read(p)) for p in LEVELS))
    buf = BytesIO()
    np.savez_compressed(buf, inches=data)
    publish(increment_path(paths[0].parent, model, run, hour), buf.getvalue())
    return data


def totals(current: Path, hour: int, lookback: dict[int, Path],
           requested: list[str]) -> dict[str, np.ndarray]:
    """Sum consecutive increments once. Never bridge missing hours or substitute rain."""
    source = identity(current)
    if not source or hour < 1:
        return {}
    model, run = source
    targets = {key: min(hour, PRODUCTS[key]) for key in requested if key in PRODUCTS}
    result = {}
    total = None
    for count in range(1, max(targets.values(), default=0)+1):
        h = hour-count+1
        cache = increment_path(current.parent, model, run, h)
        try:
            with np.load(cache, allow_pickle=False) as saved:
                data = saved["inches"]
        except FileNotFoundError:
            path = current if h == hour else lookback.get(h)
            if path is None or identity(path) != source:
                break
            data = build_increment([path], model, run, h)
            if data is None:
                break
        total = data if total is None else total + data
        for key, length in targets.items():
            if count == length:
                result[key] = total
    return result
