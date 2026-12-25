"""Read measured APRSWXNET reports from the NOAA MADIS public mesonet files.

Use only sensor values and metadata. Neither MADIS QC decisions nor interpolated,
model-filled or reduced weather fields are used. Keep only a compact snapshot of
recent complete reports per hour. No station identifiers go to the website.
"""

from __future__ import annotations

import argparse
import gzip
import io
import logging
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
import shapely

from .coverage import BASE

LOG = logging.getLogger(__name__)
FOLDER = BASE / "conus" / "cwop"
SERVER = "https://madis-data.ncep.noaa.gov/madisPublic/data/"
PRODUCT = "LDAD/mesonet/netCDF/"
SOURCE = SERVER + PRODUCT
AGENT = "WXViewer-CWOP/1.0 (https://www.vibeprojects.us/wx/)"
SAMPLE = np.dtype(
    [
        ("site", "S18"),
        ("lat", "<f4"),
        ("lon", "<f4"),
        ("height", "<f4"),
        ("time", "<i8"),
        ("received", "<i8"),
        ("temp", "<f4"),
        ("rh", "<f4"),
        ("altimeter", "<f4"),
        ("wind", "<f4"),
    ]
)


def name(t: int) -> str:
    """t is the end of the observation hour in UTC."""
    return datetime.fromtimestamp((t - 1) * 3600, UTC).strftime("%Y%m%d_%H00")


def packed(t: int) -> Path:
    return FOLDER / (name(t) + ".npy")


def decode(raw: bytes, t: int) -> np.ndarray:
    import netCDF4

    with netCDF4.Dataset("observations", memory=raw) as ds:
        ds.set_auto_mask(False)

        def text(key: str) -> np.ndarray:
            v = ds[key][:]
            return np.char.strip(v.view(f"S{v.shape[1]}")[:, 0])

        index = np.flatnonzero(text("dataProvider") == b"APRSWXNET")
        out = np.empty(len(index), SAMPLE)
        out["site"] = text("stationId")[index]
        for target, field, unit in (
            ("temp", "temperature", "kelvin"),
            ("rh", "relHumidity", "percent"),
            ("wind", "windSpeed", "meter/sec"),
            ("altimeter", "altimeter", "pascal"),
            ("time", "observationTime", "seconds since 1970"),
            ("received", "receivedTime", "seconds since 1970"),
            ("lat", "latitude", "degree"),
            ("lon", "longitude", "degree"),
            ("height", "elevation", "meter"),
        ):
            data = ds[field]
            if not data.units.lower().startswith(unit):
                raise ValueError(f"Unexpected {field} units {data.units}")
            out[target] = data[:][index]
    # Replace float fill sentinels before unit conversion to avoid overflow.
    for key in ("temp", "rh", "altimeter", "wind"):
        out[key][np.abs(out[key]) > 1e7] = np.nan
    out["temp"] = (out["temp"] - 273.15) * 1.8 + 32
    out["altimeter"] *= 0.01
    out["wind"] *= 2.2369363
    for key, lo, hi in [
        ("temp", -85, 135),
        ("rh", 1, 100),
        ("altimeter", 920, 1080),
        ("wind", 0, 149),
    ]:
        v = out[key]
        v[~((v >= lo) & (v <= hi))] = np.nan
    seconds = t * 3600
    good = (
        (out["site"] != b"")
        & (out["time"] >= seconds - 1800)
        & (out["time"] < seconds)
        & (out["received"] >= out["time"] - 120)
        & (out["received"] <= seconds + 15 * 60)
        & np.isfinite(out["temp"])
        & (out["height"] >= -110)
        & (out["height"] <= 4400)
        & (out["lon"] >= -125)
        & (out["lon"] <= -66)
        & (out["lat"] >= 24)
        & (out["lat"] <= 50)
    )
    out = out[good]
    border = shapely.from_wkb((BASE / "conus" / "footprint.wkb").read_bytes())
    shapely.prepare(border)
    out = out[shapely.intersects_xy(border, out["lon"], out["lat"])]
    order = np.lexsort((-out["time"], out["site"]))
    rows = out[order]
    if not len(rows):
        raise ValueError("No recent CWOP reports")
    return rows[np.r_[True, rows["site"][1:] != rows["site"][:-1]]]


def collect(
    session: requests.Session, t: int, local: Path | None = None, *, cache: bool = True
) -> np.ndarray:
    path = packed(t)
    if path.is_file():
        return np.load(path, allow_pickle=False)
    if t * 3600 > time.time():
        raise ValueError("Future CWOP hour")
    if local:
        compressed = local.read_bytes()
    else:
        stamp = datetime.fromtimestamp((t - 1) * 3600, UTC)
        location = (
            SERVER + f"archive/{stamp:%Y/%m/%d}/" + PRODUCT
            if time.time() - t * 3600 > 48 * 3600
            else SOURCE
        )
        with session.get(
            location + name(t) + ".gz",
            headers={"User-Agent": AGENT, "Accept-Encoding": "identity"},
            timeout=(10, 75),
        ) as response:
            response.raise_for_status()
            compressed = response.content
    raw = gzip.decompress(compressed) if compressed[:2] == b"\x1f\x8b" else compressed
    result = decode(raw, t)
    if not cache:
        return result
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f, result, allow_pickle=False)
    tmp.replace(path)
    LOG.info(
        "%s %d reports, %d with humidity",
        name(t),
        len(result),
        np.isfinite(result["rh"]).sum(),
    )
    return result


def parse(t: str) -> int:
    if not re.fullmatch("[0-9]{10}", t):
        raise ValueError("Expected YYYYMMDDHH UTC")
    return int(datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=UTC).timestamp() // 3600)


def archive_hours(year: int) -> np.ndarray:
    """Sample across seasons and diurnal cycles, independent of weather."""
    rng = np.random.default_rng(1700 + year)
    start = parse(f"{year}010100")
    end = parse(f"{year}122000") if year == 2026 else parse(f"{year + 1}010100")
    blocks = np.arange(start + 48, end - 96, 72)
    return blocks + rng.integers(0, 72, size=len(blocks))


def archive(year: int, lag: int = 0) -> None:
    """One sample in each 72-hour block. Leave persistent archives on the provider."""
    with requests.Session() as session:
        errors = 0
        for t in archive_hours(year) - lag:
            if packed(t).exists():
                continue
            try:
                collect(session, int(t))
                errors = 0
            except (requests.RequestException, ValueError, OSError, RuntimeError) as exc:
                LOG.warning("Missing %s %.160s", name(t), exc)
                errors += 1
                if errors >= 4:
                    raise
                time.sleep(15 * errors)
            time.sleep(5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=parse)
    parser.add_argument("--end", type=parse)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    with requests.Session() as session:
        for t in range(args.start, (args.end or args.start) + 1):
            cached = packed(t).exists()
            try:
                data = collect(session, t, args.local, cache=not args.export)
            except requests.RequestException as exc:
                if not args.end:
                    raise
                LOG.warning("Missing %s %s", name(t), exc)
                time.sleep(15)
                continue
            if args.export:
                stream = io.BytesIO()
                np.save(stream, data, allow_pickle=False)
                sys.stdout.buffer.write(stream.getvalue())
            if args.end and not cached:
                time.sleep(4)
