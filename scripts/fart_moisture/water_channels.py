"""Collect paired upper and lower water-vapor brightness on the FART test dates.

Keep calibrated ABI observations and bitwise source receipts only. Require
identical scene starts, the same satellite and creation by the launch time.
Older archive object modification times may reflect later migrations. Record
those times and report results separately for demonstrably timely delivery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pipeline.plains import echo_satellite
from pipeline.plains.coverage import EXTENDED, ROOT
from pipeline.plains.domain import grid
from pipeline.plains.sensors import PAD

LOG = logging.getLogger(__name__)
BANDS = ("08", "10")
STORE = ROOT / "storm_growth" / "environment-v2"
FORMAT = re.compile(
    r"ABI-L2-CMIPC/(\d{4}/\d{3}/\d{2})/OR_ABI-L2-CMIPC-M6C(08|09|10)_G(16|19)"
    r"_s(\d{14})_e(\d{14})_c(\d{14})\.nc"
)


def clock(stamp: str) -> float:
    return (
        datetime.strptime(stamp[:-1], "%Y%j%H%M%S").replace(tzinfo=UTC).timestamp()
        + int(stamp[-1]) / 10
    )


def matched(key: str, reference: str, band: str, deadline: float) -> bool:
    """Constrain both scan and file production times with subsecond precision."""
    m, ref = FORMAT.fullmatch(key), FORMAT.fullmatch(reference)
    if not m or not ref or ref[2] != "09" or band not in BANDS or m[2] != band:
        return False
    if any(m[i] != ref[i] for i in (1, 3, 4)):
        return False
    start, end, created = (clock(m[i]) for i in (4, 5, 6))
    return bool(start < end <= created <= deadline and abs(end - clock(ref[5])) <= 12)


@lru_cache(maxsize=1)
def connection() -> requests.Session:
    sess = requests.Session()
    sess.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504)
            )
        ),
    )
    return sess


def read_file(reference: str, band: str, issue: int) -> tuple[bytes, dict] | None:
    m = FORMAT.fullmatch(reference)
    if not m or m[2] != "09" or band not in BANDS:
        raise ValueError("Expected a GOES-East ABI water vapor scene")
    prefix = reference.partition("_e")[0].replace("M6C09", "M6C" + band)
    url = f"https://noaa-goes{m[3]}.s3.amazonaws.com/"
    sess = connection()
    listing = sess.get(url, params={"list-type": 2, "prefix": prefix}, timeout=(7, 22))
    listing.raise_for_status()
    tree = ElementTree.fromstring(listing.content)
    if tree.findtext("{*}IsTruncated", "false") != "false":
        raise ValueError("Truncated ABI listing")
    for item in tree.findall("{*}Contents"):
        key = item.findtext("{*}Key", "")
        if not matched(key, reference, band, issue * 3600):
            continue
        size = int(item.findtext("{*}Size", "0"))
        arrival = datetime.fromisoformat(
            item.findtext("{*}LastModified", "")
        ).timestamp()
        if not 0 < size <= 20_000_000:
            raise ValueError("Unexpected ABI size")
        response = sess.get(url + key, timeout=(9, 55))
        response.raise_for_status()
        blob = response.content
        if len(blob) != size:
            raise ValueError("Truncated ABI scene")
        receipt = {
            "key": key,
            "bytes": size,
            "last_modified": arrival,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "timely": arrival <= issue * 3600,
        }
        return blob, receipt
    return None


@lru_cache(maxsize=2)
def coords(
    height: float,
    origin: float,
    axis: str,
    a: float,
    b: float,
    x0: float,
    x1: float,
    nx: int,
    y0: float,
    y1: float,
    ny: int,
) -> tuple[np.ndarray, np.ndarray]:
    from pyproj import Proj

    project = Proj(proj="geos", h=height, lon_0=origin, sweep=axis, a=a, b=b)
    x, y = project(*(f[::2, ::2] for f in grid(PAD)))
    col = (x / height - x0) * (nx - 1) / (x1 - x0)
    row = (y / height - y0) * (ny - 1) / (y1 - y0)
    return row.astype("f"), col.astype("f")


def extract(raw: bytes, key: str) -> np.ndarray:
    """Sample at 6 km with a missing marker. Reject masked or degraded pixels."""
    from netCDF4 import Dataset
    from scipy.ndimage import map_coordinates

    m = FORMAT.fullmatch(key)
    if not m or m[2] not in BANDS:
        raise ValueError("Unknown ABI scene")
    with Dataset("observation.nc", memory=raw) as ds:
        field = ds["CMI"]
        if (
            ds.platform_ID != "G" + m[3]
            or int(ds["band_id"][0]) != int(m[2])
            or field.units != "K"
            or abs(
                datetime.fromisoformat(ds.time_coverage_end).timestamp() - clock(m[5])
            )
            >= 1.0
            or abs(
                datetime.fromisoformat(ds.time_coverage_start).timestamp() - clock(m[4])
            )
            >= 1.0
        ):
            raise ValueError("Mismatched brightness measurement")
        g = ds["goes_imager_projection"]
        x, y = (np.asarray(ds[k][:], float) for k in ("x", "y"))
        if (
            field.shape != (len(y), len(x))
            or not 2000 <= len(x) <= 3000
            or not 1000 <= len(y) <= 2000
            or x[-1] <= x[0]
            or y[-1] >= y[0]
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Unexpected CONUS navigation")
        ij = coords(
            g.perspective_point_height,
            g.longitude_of_projection_origin,
            g.sweep_angle_axis,
            g.semi_major_axis,
            g.semi_minor_axis,
            x[0],
            x[-1],
            len(x),
            y[0],
            y[-1],
            len(y),
        )
        temp = field[:].astype("f").filled(np.nan)
        temp[(ds["DQF"][:].filled(3) > 1) | (temp < 150) | (temp > 355)] = np.nan
        result = map_coordinates(temp, ij, order=1, cval=np.nan)
        return echo_satellite.pack(result - 273.15)


def check(path: Path, obs: Path) -> None:
    with np.load(obs) as z:
        issue = int(z["issue"])
        keys = z["keys"]
        echo_satellite.check_times(issue, z["stamps"], keys)
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        values = z["data"]
        if (
            info["issue"] != issue
            or info["name"] != obs.name
            or info["reference"] != keys.tolist()
            or values.dtype != np.int8
            or values.ndim != 3
            or values.shape[0] != 4
            or len(info["channels"]) != 4
        ):
            raise ValueError("Incompatible extra channels")
        for i, item in enumerate(info["channels"]):
            if (
                not matched(
                    item["key"], str(keys[2 * (i // 2) + 1]), BANDS[i % 2], issue * 3600
                )
                or item["timely"] != (item["last_modified"] <= issue * 3600)
                or len(item["sha256"]) != 64
            ):
                raise ValueError("Bad archive receipt")


def fetch(day: int, folder: Path) -> tuple[int, str, int, int]:
    path = folder / f"{day}.npz"
    source = echo_satellite.STORE / path.name
    if path.exists():
        check(path, source)
        return day, "cached", 0, 0
    if shutil.disk_usage(folder).free < 16 * 2**30:
        raise RuntimeError("Insufficient remaining space")
    with np.load(source) as z:
        issue = int(z["issue"])
        keys = z["keys"]
        echo_satellite.check_times(issue, z["stamps"], keys)
        if int(z["day"]) != day:
            raise ValueError("Mismatched ABI archive")
    fields, receipts = [], []
    for reference in keys[1::2]:
        for band in BANDS:
            try:
                result = read_file(str(reference), band, issue)
                if result is None:
                    return day, "unavailable", 0, 0
                raw, receipt = result
                fields.append(extract(raw, receipt["key"]))
                receipts.append(receipt)
                del result, raw
            except (
                requests.RequestException,
                OSError,
                RuntimeError,
                KeyError,
                ValueError,
                ElementTree.ParseError,
            ) as exc:
                return day, str(exc)[:180], 0, 0
    info = {
        "name": source.name,
        "issue": issue,
        "reference": keys.tolist(),
        "channels": receipts,
    }
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, info=json.dumps(info, allow_nan=False), data=np.stack(fields)
        )
    check(tmp, source)
    tmp.replace(path)
    return (
        day,
        "saved",
        sum(r["bytes"] for r in receipts),
        int(all(r["timely"] for r in receipts)),
    )


def calendar() -> list[int]:
    return sorted(
        int(p.stem)
        for part in ("expanded", "development", "check")
        for p in (STORE / part).glob("*.npz")
    )


def collect(folder: Path, days: list[int], workers: int) -> None:
    if not EXTENDED or not days or not 1 <= workers <= 3:
        raise ValueError("Use the extended grid and a bounded data selection")
    folder.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    size = new = used = timely = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (day, status, n, early) in enumerate(
            pool.map(partial(fetch, folder=folder), days), 1
        ):
            size += n
            timely += early
            new += status == "saved"
            used += status in ("saved", "cached")
            if status not in ("saved", "cached"):
                LOG.warning("%s %s", day, status)
            if i <= workers or i % 15 == 0 or i == len(days):
                LOG.info(
                    "%d/%d %s available=%d new=%d arrived=%d %.1f MB %.1fs",
                    i,
                    len(days),
                    day,
                    used,
                    new,
                    timely,
                    size / 1e6,
                    time.monotonic() - t,
                )
            if i >= 10 and not used:
                raise RuntimeError("No matching channels")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=240)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    collect(args.folder, calendar()[args.start : args.start + args.count], args.workers)
