"""Rolling IFS and AIFS snowfall from cumulative snow water and 3/6-hour profiles."""
from __future__ import annotations

from io import BytesIO
from itertools import pairwise
from pathlib import Path
import re

import eccodes
import numpy as np

from . import kuchera
from .models import aifs, ecmwf
from .models.ecmwf import SNOW_LEVELS
from .raster import publish

FIXED = {"snow_10to1_6hr": 6, "snow_10to1_12hr": 12}
PRODUCTS = {**kuchera.PRODUCTS, **FIXED}


def run_id(path: Path) -> str | None:
    match = re.search(r"(\d{10})0000-\d+h-oper-fc\.grib2$", path.name)
    return match[1] if match else None


def _read(path: Path, run: str, hour: int, profile: bool,
          grid: str | None) -> tuple[dict, str | None]:
    """Read run-total snowfall in metres and optionally the ending profile."""
    from .processor import _extract_field

    fields = {}
    with path.open("rb") as stream:
        while (gid := eccodes.codes_grib_new_from_file(stream)) is not None:
            try:
                get = eccodes.codes_get
                key = get(gid, "shortName")
                if key == "sf":
                    if get(gid, "stepType") != "accum" or get(gid, "startStep") != 0:
                        continue
                    if get(gid, "units") not in ("m", "m of water equivalent", "kg m**-2"):
                        raise ValueError("Expected ECMWF snowfall water equivalent in metres")
                elif not profile or get(gid, "stepType") != "instant":
                    continue
                elif key == "t" and get(gid, "typeOfLevel") == "isobaricInhPa":
                    key = get(gid, "level")
                    if key not in SNOW_LEVELS:
                        continue
                elif key not in ("2t", "sp"):
                    continue
                geometry = get(gid, "md5GridSection")
                if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:]) * 100
                        or get(gid, "endStep") != hour or grid not in (None, geometry)):
                    raise ValueError("Inconsistent ECMWF snow grid or forecast time")
                grid = geometry
                fields[key] = _extract_field(gid).values
                if key == "sf" and get(gid, "units") == "kg m**-2":
                    fields[key] *= 0.001
                if not profile:
                    break
            finally:
                eccodes.codes_release(gid)
    return fields, grid


def totals(current: Path, hour: int, history: dict[int, Path],
           requested: list[str]) -> dict[str, np.ndarray]:
    """Difference the full window for 10:1. Apply Kuchera to each interval separately."""
    run = run_id(current)
    targets = {k: PRODUCTS[k] for k in requested if k in PRODUCTS and PRODUCTS[k] <= hour}
    ai = current.name.startswith("subset_aifs__")
    source = aifs if ai else ecmwf
    cache_model = "aifs" if ai else ("ifsfine" if current.name.startswith("subset_ifs01__") else "ecmwf")
    if not run or hour not in source.HOURS or not targets:
        return {}

    variable = max((n for k, n in targets.items() if k in kuchera.PRODUCTS), default=0)
    starts = source.snow_lookback(hour, variable)
    endpoints = {hour - n for k, n in targets.items() if k in FIXED}
    if endpoints:
        endpoints.add(hour)
    increments = {}
    missing = {}
    # Reuse computed intervals on successive frames and point queries.
    for start, end in pairwise([*starts, hour]):
        cache = kuchera.increment_path(current.parent, cache_model, run, end)
        try:
            with np.load(cache, allow_pickle=False) as saved:
                increments[start] = saved["inches"]
        except FileNotFoundError:
            missing[end] = start, cache
            endpoints.update((start, end))

    water = {}
    grid = None
    for h in sorted(endpoints):
        path = current if h == hour else history.get(h)
        if not path or run_id(path) != run:
            continue
        fields, grid = _read(path, run, h, h in missing, grid)
        if "sf" not in fields:
            continue
        water[h] = fields["sf"]
        if h in missing:
            start, cache = missing[h]
            if start not in water or not {"2t", "sp", *SNOW_LEVELS}.issubset(fields):
                continue
            mm = np.maximum(water[h] - water[start], 0) * 1000
            inches = kuchera.hourly_snow(fields["2t"], fields["sp"], mm,
                                         ((p, fields[p]) for p in SNOW_LEVELS))
            increments[start] = inches
            buf = BytesIO()
            np.savez_compressed(buf, inches=inches)
            publish(cache, buf.getvalue())

    result = {}
    for key, length in targets.items():
        left = hour - length
        if key in FIXED:
            if left in water and hour in water:
                result[key] = np.maximum(water[hour] - water[left], 0) * (10 / 0.0254)
        else:
            window = source.snow_lookback(hour, length)
            if all(h in increments for h in window):
                result[key] = sum(increments[h] for h in reversed(window))
    return result
