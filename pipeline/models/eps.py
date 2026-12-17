"""ECMWF ensemble products, cropped at native quarter-degree resolution.

The official post-processed files bundle many valid times. For quantities
outside that package use all 50 perturbed forecasts, preserving member identity
when differencing cumulative snowfall.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from threading import Lock

import eccodes
import numpy as np
import requests

from ..raster import publish
from .global_feeds import _ec_path, index, messages

POST = {
    ("em", "msl", None): "mslp",
    ("em", "t", "850"): "temp_850mb",
    ("em", "t", "500"): "temp_500mb",
    ("em", "gh", "500"): "gh_500mb",
    ("es", "t", "850"): "temp_850mb_spread",
    ("es", "gh", "500"): "gh_500mb_spread",
}
PARAM_SEARCH_STRINGS = {key: f":{param}:{level}:pl:" for (kind, param, level), key in POST.items()
                        if kind == "em" and level}
PARAM_SEARCH_STRINGS["gh_850mb"] = ":gh:850:pl:"
RAIN = (1, 10, 25, 50)
SNOW = (1, 3, 6, 12, 18)
MEMBERS = frozenset(range(1, 51))
_locks = [Lock() for _ in range(16)]
# The source runs west to east from 180° and north to south from 90°.
LAT = np.arange(65, 9.99, -.25, dtype=np.float32)
LON = np.arange(-150, -44.99, .25, dtype=np.float32)


def _field(data: bytes, row: dict, run: str, hour: int) -> np.ndarray:
    """Reject different runs, grids, accumulation periods or perturbed members."""
    gid = eccodes.codes_new_from_message(data)
    try:
        get = eccodes.codes_get
        if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:])*100
                or get(gid, "endStep") != hour or get(gid, "Ni") != 1440 or get(gid, "Nj") != 721
                or get(gid, "latitudeOfFirstGridPointInDegrees") != 90
                or get(gid, "longitudeOfFirstGridPointInDegrees") % 360 != 180
                or get(gid, "shortName") != row["param"]):
            raise ValueError("Inconsistent EPS record")
        if row["type"] == "pf" and get(gid, "perturbationNumber") != int(row["number"]):
            raise ValueError("Mismatched EPS member")
        if row["param"] == "sf" and (get(gid, "startStep") != 0 or
                get(gid, "units") not in ("m", "m of water equivalent")):
            raise ValueError("Expected cumulative EPS snow water in metres")
        if row["type"] == "ep" and (get(gid, "startStep") != hour - 24 or get(gid, "units") != "%"):
            raise ValueError("Expected 24-hour EPS probability in percent")
        raw = eccodes.codes_get_values(gid).reshape(721, 1440)
        grid = raw[100:100 + LAT.size, 120:120 + LON.size].astype(np.float32)
        if get(gid, "bitmapPresent"):
            grid[grid == get(gid, "missingValue")] = np.nan
        return grid
    finally:
        eccodes.codes_release(gid)


def _members(session: requests.Session, root: str, run: str, hour: int, param: str,
             level: str | None = None) -> np.ndarray:
    url = root + "/" + _ec_path("eps", run, hour, "ef")
    level_type = "pl" if level else "sfc"
    rows = [r for r in index(session, url) if r["type"] == "pf" and r["param"] == param
            and r["levtype"] == level_type and r.get("levelist") == level and r["step"] == str(hour)]
    if len(rows) != len(MEMBERS) or {int(r["number"]) for r in rows} != MEMBERS:
        raise ValueError(f"Incomplete EPS {param} ensemble")
    output = np.empty((len(rows), LAT.size, LON.size), dtype=np.float32)
    for row, data in messages(session, url, rows):
        output[int(row["number"]) - 1] = _field(data, row, run, hour)
    return output


def _snow_water(session: requests.Session, root: str, run: str, hour: int, directory: Path) -> np.ndarray:
    """An adjacent 24-hour window may be processing on another download thread."""
    path = directory / f"eps_{run[:8]}_{run[8:]}_f{hour:03d}.sf.npz"
    with _locks[hour // 24 % len(_locks)]:
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                return saved["sf"]
        values = _members(session, root, run, hour, "sf")
        stream = BytesIO()
        np.savez_compressed(stream, sf=values)
        publish(path, stream.getvalue())
        return values


def snow_probabilities(end: np.ndarray, start: np.ndarray | float) -> dict[str, np.ndarray]:
    """24-hour member fractions for a fixed 10:1 ratio, excluding rain."""
    amounts = (end - start) * (10 / .0254)
    valid = np.isfinite(amounts).all(axis=0)
    return {f"eps_snow_24h_{n}in": np.where(valid, (amounts >= n).mean(axis=0, dtype=np.float32)*100, np.nan)
            for n in SNOW}


def build(session: requests.Session, root: str, run: str, hour: int, directory: Path) -> bytes:
    """Cache one forecast step with native values for rendering and point queries."""
    url = root + "/" + _ec_path("eps", run, 240 if hour <= 240 else 360, "ep")
    wanted = dict(POST)
    if hour >= 24 and hour % 12 == 0:
        wanted.update({("ep", f"tpg{mm}", None): f"eps_precip_24h_{mm}mm" for mm in RAIN})
    rows = []
    for row in index(session, url):
        key = row["type"], row["param"], row.get("levelist")
        step = f"{hour-24}-{hour}" if row["type"] == "ep" else str(hour)
        if row["step"] == step and key in wanted:
            rows.append({**row, "key": wanted.pop(key)})
    if wanted:
        raise ValueError(f"Missing EPS products {list(wanted.values())}")
    fields = {}
    for row, data in messages(session, url, rows):
        values = _field(data, row, run, hour)
        if row["key"] == "mslp":
            values /= 100
        elif row["type"] == "em" and row["param"] == "t":
            values = (values - 273.15) * 1.8 + 32
        fields[row["key"]] = values
    temps = _members(session, root, run, hour, "2t")
    fields["temp_2m"] = (temps.mean(axis=0) - 273.15) * 1.8 + 32
    fields["temp_2m_spread"] = temps.std(axis=0)
    del temps
    # The post-processed files only carry mean heights at 1000, 500 and 300 hPa.
    fields["gh_850mb"] = _members(session, root, run, hour, "gh", "850").mean(axis=0)
    if hour and hour % 24 == 0:
        prior = _snow_water(session, root, run, hour - 24, directory) if hour > 24 else 0.0
        current = _snow_water(session, root, run, hour, directory)
        fields.update(snow_probabilities(current, prior))
    stream = BytesIO()
    np.savez(stream, **fields)
    return stream.getvalue()


def decode(path: Path, params: list[str], hour: int) -> dict:
    """Load only the requested fields from a processed ensemble hour."""
    run = datetime.strptime(path.name.split("_f")[0], "eps_%Y%m%d_%H")
    valid = run + timedelta(hours=hour)
    with np.load(path, allow_pickle=False) as fields:
        return {key: {"lat": LAT, "lon": LON, "valid_time": valid, "data": fields[key],
                      "start_step": hour - 24 if key.startswith("eps_") else hour}
                for key in params if key in fields}
