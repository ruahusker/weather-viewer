"""Source-specific forecast files for the global feeds outside Herbie templates."""
from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Iterator

import eccodes
import requests

from . import aigfs, ecmwf, nomads
from ..raster import publish

logger = logging.getLogger(__name__)
ECMWF_ROOTS = ("https://storage.googleapis.com/ecmwf-open-data",
               "https://data.ecmwf.int/forecasts",
               "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com")
# The 31-member reconstruction takes 124 requests per hour. Leave the shared
# NOMADS allowance available for feeds that have no public bucket.
GEFS_ROOTS = ("https://noaa-gefs-pds.s3.amazonaws.com",)
CACHE_DIRS = {"aigfs": "aigfs", "aifs": "aifs", "eps": "eps", "ecmwf": "ifs", "gefs": "gefs"}


def handles(model: str, hour: int) -> bool:
    return model in CACHE_DIRS and (model != "gefs" or hour > 240)


def cache_path(root: Path, model: str, run: str, hour: int) -> Path:
    """Keep resolutions separate even when replacing a cycle in place."""
    directory = root / CACHE_DIRS[model] / run[:8]
    if model in ("ecmwf", "aifs"):
        tag = "ifs01" if model == "ecmwf" else "aifs"
        return directory / f"subset_{tag}__{run}0000-{hour}h-oper-fc.grib2"
    ext = "npz" if model == "eps" else "grib2"
    return directory / f"{model}_{run[:8]}_{run[8:]}_f{hour:03d}.{ext}"


def _ec_path(model: str, run: str, hour: int, part: str = "") -> str:
    base = f"{run[:8]}/{run[8:]}z"
    if model == "eps":
        return f"{base}/ifs/0p25/enfo/{run}0000-{hour}h-enfo-{part}"
    grid = "ifs/0p1" if model == "ecmwf" else "aifs-single/0p25"
    suffix = f"-{part}" if part else ""
    return f"{base}/{grid}/oper/{run}0000-{hour}h-oper-fc{suffix}"


def _ai_url(run: str, hour: int, part: str) -> str:
    return (f"{nomads.NOMADS_BASE}/aigfs/prod/aigfs.{run[:8]}/{run[8:]}/model/atmos/grib2/"
            f"aigfs.t{run[8:]}z.{part}.f{hour:03d}.grib2")


def available(model: str, dt: datetime) -> bool:
    run = dt.strftime("%Y%m%d%H")
    if model == "aigfs":
        return nomads.url_exists(_ai_url(run, 0, "pres"), model)
    if model == "eps":
        path = _ec_path(model, run, 240, "ep")
    else:
        path = _ec_path(model, run, 0, "pl" if model == "ecmwf" else "")
    for root in ECMWF_ROOTS:
        try:
            if requests.head(f"{root}/{path}.index", timeout=5, allow_redirects=True).ok:
                return True
        except requests.RequestException:
            continue
    return False


def _get(session: requests.Session, url: str, span: tuple[int, int] | None = None) -> bytes:
    """Use half-open byte intervals and refuse servers ignoring Range requests."""
    headers = {}
    if span:
        start, stop = span
        headers["Range"] = f"bytes={start}-{stop-1}"
    if url.startswith(nomads.NOMADS_BASE):
        with nomads.open_url(url, headers=headers, timeout=60) as resp:
            status, data = resp.status, resp.read()
    else:
        with session.get(url, headers=headers, timeout=45, stream=True) as resp:
            resp.raise_for_status()
            if span and resp.status_code != 206:
                raise ValueError("Expected a byte range")
            status, data = resp.status_code, resp.content
    if span and (status != 206 or len(data) != stop - start):
        raise ValueError("Incomplete forecast range")
    return data


def index(session: requests.Session, url: str) -> list[dict]:
    return [json.loads(line) for line in _get(session, url + ".index").splitlines() if line]


def messages(session: requests.Session, url: str, records: list[dict]) -> Iterator[tuple[dict, bytes]]:
    """Coalesce nearby messages and check every GRIB boundary before publishing."""
    groups: list[list[dict]] = []
    stop = 0
    for row in sorted(records, key=lambda r: r["_offset"]):
        start = row["_offset"]
        if not groups or start - stop > 350000 or start - groups[-1][0]["_offset"] > 12000000:
            groups.append([])
        groups[-1].append(row)
        stop = start + row["_length"]
    for group in groups:
        start = group[0]["_offset"]
        stop = group[-1]["_offset"] + group[-1]["_length"]
        chunk = _get(session, url + ".grib2", (start, stop))
        for row in group:
            offset = row["_offset"] - start
            data = chunk[offset:offset + row["_length"]]
            if data[:4] != b"GRIB" or data[-4:] != b"7777" or int.from_bytes(data[8:16], "big") != len(data):
                raise ValueError("Invalid forecast message")
            yield row, data


def _deterministic(session: requests.Session, root: str, model: str, run: str, hour: int) -> bytes:
    patterns = ecmwf.PARAM_SEARCH_STRINGS
    if model == "aifs":
        from .aifs import PARAM_SEARCH_STRINGS as patterns
    wanted = {key: re.compile(pattern) for key, pattern in patterns.items()}
    parts = ("sfc", "pl") if model == "ecmwf" else ("",)
    payload = bytearray()
    for part in parts:
        url = root + "/" + _ec_path(model, run, hour, part)
        rows = []
        for row in index(session, url):
            level = row.get("levelist")
            token = f":{row['param']}:" + (f"{level}:" if level else "") + row["levtype"] + ":"
            key = next((k for k, rx in wanted.items() if rx.fullmatch(token)), None)
            if key:
                rows.append(row)
                del wanted[key]
        for _, data in messages(session, url, rows):
            payload.extend(data)
    if wanted:
        raise ValueError(f"Missing {model} records {list(wanted)}")
    return bytes(payload)


def _aigfs_terrain(session: requests.Session, run: str, directory: Path) -> None:
    """Use only the matching GFS analysis terrain to mask underground levels."""
    path = aigfs.terrain_path(directory, run)
    if path.is_file():
        return
    cycle = run[8:]
    url = (f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run[:8]}/{cycle}/atmos/"
           f"gfs.t{cycle}z.pgrb2.0p25.f000")
    rows = nomads.parse_idx(_get(session, url + ".idx").decode())
    start, end, _ = next(row for row in rows if ":HGT:surface:" in row[2])
    data = _get(session, url, (start, end + 1))
    gid = eccodes.codes_new_from_message(data)
    try:
        aigfs.validate_terrain(gid, run)
    finally:
        eccodes.codes_release(gid)
    publish(path, data)


def _aigfs(session: requests.Session, run: str, hour: int) -> bytes:
    # Surface files contain both a six-hour amount and a run total. Keep
    # just the six-hour amount so the accumulation window is unambiguous.
    url = _ai_url(run, hour, "sfc")
    sfc = _get(session, url)
    result = bytearray()
    wanted = {"10u", "10v", "2t", "prmsl"}
    if hour:
        wanted.add("tp")
    while sfc:
        size = int.from_bytes(sfc[8:16], "big")
        if size < 20 or sfc[:4] != b"GRIB" or sfc[size-4:size] != b"7777":
            raise ValueError("Invalid AIGFS surface GRIB")
        gid = eccodes.codes_new_from_message(sfc[:size])
        try:
            get = eccodes.codes_get
            name = get(gid, "shortName")
            if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:]) * 100
                    or get(gid, "endStep") != hour):
                raise ValueError("Inconsistent AIGFS surface forecast time")
            step = get(gid, "stepType")
            if name in wanted and (step == "instant" if name != "tp" else
                                   step == "accum" and get(gid, "startStep") == hour - 6):
                result.extend(sfc[:size])
                wanted.remove(name)
        finally:
            eccodes.codes_release(gid)
        sfc = sfc[size:]
    if wanted:
        raise ValueError(f"Missing AIGFS surface records {wanted}")
    url = _ai_url(run, hour, "pres")
    rows = nomads.parse_idx(_get(session, url + ".idx").decode())
    # One range per parameter group, with unused pressure levels discarded.
    for name, levels in aigfs.PRESSURE_LEVELS.values():
        selected = [(a, b + 1) for a, b, line in rows if any(f":{name}:{p} mb:" in line for p in levels)]
        if len(selected) != len(levels):
            raise ValueError(f"Missing AIGFS {name} fields")
        start = selected[0][0]
        data = _get(session, url, (start, selected[-1][1]))
        for a, b in selected:
            msg = data[a-start:b-start]
            if msg[:4] != b"GRIB" or msg[-4:] != b"7777":
                raise ValueError("Invalid AIGFS pressure GRIB")
            result.extend(msg)
    return bytes(result)


def _gefs_surface(session: requests.Session, root: str, run: str, hour: int) -> bytes:
    """Reconstruct the three missing means from control plus 30 perturbations."""
    base = f"{root}/gefs.{run[:8]}/{run[8:]}/atmos/pgrb2bp5"
    suffix = f"t{run[8:]}z.pgrb2b.0p50.f{hour:03d}"
    keys = (":GUST:surface:", ":DPT:2 m above ground:", ":CAPE:surface:")
    sums = {}
    templates = {}
    geometry = None
    for member in range(31):
        name = "gec00" if member == 0 else f"gep{member:02d}"
        url = f"{base}/{name}.{suffix}"
        rows = nomads.parse_idx(_get(session, url + ".idx").decode())
        for key in keys:
            start, end, _ = next(row for row in rows if key in row[2])
            data = _get(session, url, (start, end + 1))
            gid = eccodes.codes_new_from_message(data)
            try:
                get = eccodes.codes_get
                grid = get(gid, "md5GridSection")
                if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:])*100
                        or get(gid, "endStep") != hour or get(gid, "perturbationNumber") != member
                        or geometry not in (None, grid)
                        or get(gid, "numberOfMissing")):
                    raise ValueError(f"Inconsistent GEFS {name} {key}")
                geometry = grid
                if not member:
                    templates[key] = data
                    sums[key] = eccodes.codes_get_values(gid)
                else:
                    sums[key] += eccodes.codes_get_values(gid)
            finally:
                eccodes.codes_release(gid)

    output = bytearray()
    for key, data in templates.items():
        gid = eccodes.codes_new_from_message(data)
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 2)
            eccodes.codes_set(gid, "derivedForecast", 0)
            eccodes.codes_set(gid, "numberOfForecastsInEnsemble", 31)
            eccodes.codes_set(gid, "packingType", "grid_simple")
            eccodes.codes_set(gid, "bitsPerValue", 20)
            eccodes.codes_set_values(gid, sums[key] / 31)
            output.extend(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)
    return bytes(output)


def _gefs(session: requests.Session, root: str, run: str, hour: int) -> bytes:
    base = f"{root}/gefs.{run[:8]}/{run[8:]}/atmos/pgrb2ap5"
    suffix = f"t{run[8:]}z.pgrb2a.0p50.f{hour:03d}"
    mean = _get(session, f"{base}/geavg.{suffix}")
    url = f"{base}/gespr.{suffix}"
    rows = nomads.parse_idx(_get(session, url + ".idx").decode())
    start, end, _ = next(row for row in rows if ":HGT:500 mb:" in row[2])
    spread = _get(session, url, (start, end + 1))
    if any(data[:4] != b"GRIB" or data[-4:] != b"7777" for data in (mean, spread)):
        raise ValueError("Incomplete GEFS field")
    return mean + spread + _gefs_surface(session, root, run, hour)


def download(model: str, dt: datetime, hour: int, cache: Path) -> Path | None:
    run = dt.strftime("%Y%m%d%H")
    path = cache_path(cache, model, run, hour)
    if path.is_file() and path.stat().st_size:
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    roots = GEFS_ROOTS if model == "gefs" else ECMWF_ROOTS
    if model == "aigfs":
        roots = (nomads.NOMADS_BASE,)
    with requests.Session() as session:
        for root in roots:
            try:
                if model == "gefs":
                    data = _gefs(session, root, run, hour)
                elif model == "aigfs":
                    if hour == 0:
                        _aigfs_terrain(session, run, path.parent)
                    data = _aigfs(session, run, hour)
                elif model == "eps":
                    from .eps import build
                    data = build(session, root, run, hour, path.parent)
                else:
                    data = _deterministic(session, root, model, run, hour)
                publish(path, data)
                return path
            except (OSError, ValueError, StopIteration) as exc:
                logger.info("[%s] F%03d %s: %s", model, hour, root, exc)
    return None
