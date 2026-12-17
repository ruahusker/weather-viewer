"""Rolling GFS snowfall estimates from precipitation type, QPF and air temperature."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import eccodes
import numpy as np

from . import kuchera
from .models.gfs import SNOW_LEVELS, get_run_fxx
from .raster import publish

FIXED = {"snow_10to1_6hr": 6, "snow_10to1_12hr": 12}
PRODUCTS = {**kuchera.PRODUCTS, **FIXED}
HOURS = tuple(get_run_fxx(0))
FLAGS = ("crain", "cfrzr", "cicep", "csnow")


def lookback(hour: int, length: int = 12) -> list[int]:
    """Include the left endpoint for precipitation type and bucket subtraction."""
    return [h for h in HOURS if hour - length <= h < hour]


def run_id(path: Path) -> str | None:
    match = re.search(r"gfs\.t(\d{2})z\.pgrb2\.0p25\.f\d{3}$", path.name)
    if match and re.fullmatch(r"\d{8}", path.parent.name):
        return path.parent.name + match[1]
    return None


def _read(paths: list[Path], run: str, hour: int, bucket: int,
          current: bool, geometry: str | None = None) -> tuple[dict, str]:
    """Select only the matching bucket, instantaneous flags and ending profile."""
    from .processor import _extract_field

    required = set(FLAGS)
    if hour > bucket:
        required.add("tp")
    if current:
        required.update(("2t", "sp", "bucket_snow", *SNOW_LEVELS))
    fields = {}
    for path in paths:
        with path.open("rb") as stream:
            while (gid := eccodes.codes_grib_new_from_file(stream)) is not None:
                try:
                    get = eccodes.codes_get
                    key = get(gid, "shortName")
                    step = get(gid, "stepType")
                    if key == "tp":
                        if step != "accum" or get(gid, "startStep") != bucket:
                            continue
                    elif key == "csnow" and step == "avg":
                        if get(gid, "startStep") != bucket:
                            continue
                        key = "bucket_snow"
                    elif step != "instant":
                        continue
                    elif key == "t" and get(gid, "typeOfLevel") == "isobaricInhPa":
                        key = get(gid, "level")
                    if key not in required or key in fields:
                        continue
                    grid = get(gid, "md5GridSection")
                    if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:]) * 100
                            or get(gid, "endStep") != hour or geometry not in (None, grid)):
                        raise ValueError("Inconsistent GFS snow grid or forecast time")
                    geometry = grid
                    fields[key] = _extract_field(gid).values
                finally:
                    eccodes.codes_release(gid)
    if missing := required.difference(fields):
        raise ValueError(f"Missing GFS snow inputs at {run} F{hour:03d}: {missing}")
    return fields, geometry


def snow_water(previous: dict, current: dict) -> np.ndarray:
    """Estimate snow water in mm. Weight wet endpoints equally at phase changes."""
    qpf = np.maximum(current["tp"] - previous.get("tp", 0), 0)
    wet = sum(previous[key] + current[key] for key in FLAGS)
    # The bucket CSNOW record is categorical, not a numerical snow fraction.
    # Use it for precipitation that started and ended between samples.
    fraction = np.divide(previous["csnow"] + current["csnow"], wet,
                         out=current["bucket_snow"].copy(), where=wet != 0)
    return np.where(qpf == 0, 0, qpf * fraction)


def increment_path(directory: Path, run: str, hour: int) -> Path:
    return directory / f"gfs_{run[:8]}_{run[8:]}_f{hour:03d}.snow-v1.npz"


def build_increment(paths: list[Path], previous: Path, run: str, hour: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct both estimates for a single 1 h or 3 h interval, in inches."""
    start = HOURS[HOURS.index(hour) - 1]
    bucket = (hour - 1) // 6 * 6
    prior, geometry = _read([previous], run, start, bucket, False)
    fields, _ = _read(paths, run, hour, bucket, True, geometry)
    water = snow_water(prior, fields)
    fixed = water * (10 / 25.4)
    variable = kuchera.hourly_snow(fields["2t"], fields["sp"], water,
                                  ((p, fields[p]) for p in SNOW_LEVELS))
    buf = BytesIO()
    np.savez_compressed(buf, fixed=fixed, variable=variable)
    publish(increment_path(paths[0].parent, run, hour), buf.getvalue())
    return fixed, variable


def totals(current: Path, hour: int, history: dict[int, Path],
           requested: list[str]) -> dict[str, np.ndarray]:
    """Sum complete windows backwards in elapsed hours, including across F120."""
    run = run_id(current)
    if not run or not requested or hour not in HOURS or hour <= 0:
        return {}
    result = {}
    fixed = variable = None
    end = hour
    # Cache the new interval even before the first complete map is due.
    length = max((PRODUCTS[k] for k in requested if PRODUCTS[k] <= hour), default=1)
    for start in reversed(lookback(hour, length)):
        try:
            with np.load(increment_path(current.parent, run, end), allow_pickle=False) as saved:
                a, b = saved["fixed"], saved["variable"]
        except FileNotFoundError:
            path = current if end == hour else history.get(end)
            prior = history.get(start)
            if not path or not prior or run_id(path) != run or run_id(prior) != run:
                break
            a, b = build_increment([path], prior, run, end)
        fixed = a if fixed is None else fixed + a
        variable = b if variable is None else variable + b
        for key in requested:
            if hour - start == PRODUCTS[key]:
                result[key] = fixed if key in FIXED else variable
        end = start
    return result
