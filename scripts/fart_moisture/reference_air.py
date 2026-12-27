"""Retrieve NOAA climate reference observations, retaining hourly samples only.

One station per file. Use only the 5 minutes ending on the UTC hour for
temperature and relative humidity. See NOAA NCEI's field specification at
https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/README.txt.
Station locations were selected by geography before forecast calculation.
This inventory is for independent verification only. Never add it to a fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.terrain_trials import LOCATIONS

LOG = logging.getLogger(__name__)
URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2026/"
PATTERN = r"CRNS0101-05-2026-[a-zA-Z0-9_+.-]+\.txt"
VERSION = 1


def parse(site: dict, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Check site, clock, flags and limits. Drop missing rows by explicit time."""
    if not raw or len(raw) > 20 * 2**20:
        raise ValueError("Unexpected station record size")
    selected = []
    for line in raw.split(b"\n"):
        if not line.strip(b"\0\r "):
            continue
        if b"\0" in line or len(line.split()) != 23:
            raise ValueError("Partial station line")
        if line[17:19] == b"00":
            selected.append(line)
    if not selected:
        raise ValueError("No hour-end reports")
    src = np.loadtxt(
        BytesIO(b"\n".join(selected)), usecols=(0, 1, 2, 6, 7, 8, 15, 16), ndmin=2
    )
    wban, date, clock, lon, lat, t, rh, flag = src.T
    if (
        not np.isfinite(src).all()
        or (wban != int(site["wban"])).any()
        or (np.abs(lon - site["lon"]) > 0.05).any()
        or (np.abs(lat - site["lat"]) > 0.05).any()
        or np.any((clock % 100 != 0) | (clock > 2300) | (clock < 0))
    ):
        raise ValueError("Changed USCRN station or clock")
    day, index = np.unique(date.astype(int), return_inverse=True)
    dates = np.array(
        [f"{int(d // 10000)}-{int(d // 100 % 100):02}-{int(d % 100):02}" for d in day],
        dtype="datetime64[D]",
    )
    valid = (dates.astype(int) * 24)[index] + (clock // 100).astype(int)
    if (
        np.any(np.diff(valid) <= 0)
        or valid[0] < timestamp(2026)
        or valid[-1] > timestamp(2027)
    ):
        raise ValueError("Duplicate or invalid observation time")
    t = np.where((t >= -70) & (t <= 65), t, np.nan)
    rh = np.where((flag == 0) & (rh > 0) & (rh <= 100), rh, np.nan)
    return valid, np.column_stack((t, rh)).astype("f")


def acquire(folder: Path, limit: int = 0) -> None:
    roster = folder / "positions.json"
    if sha(roster) != LOCATIONS:
        raise ValueError("Different evaluation network")
    refs = json.loads(roster.read_bytes())["reference"]
    dest = folder / "climate"
    dest.mkdir(exist_ok=True)
    client = requests.Session()
    client.headers.update(
        {"User-Agent": "WX-Viewer/FART-reference-validation (vibeprojects.us)"}
    )
    client.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    response = client.get(URL, timeout=(10, 40))
    response.raise_for_status()
    files = set(re.findall('href="(' + PATTERN + ')"', response.text))
    if len(files) < 100:
        raise ValueError("NOAA directory unavailable")
    count = 0
    for site in refs:
        name = site["file"].replace("CRNH0203-", "CRNS0101-05-")
        path = dest / f"{site['wban']}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z["source"]) != name or int(z["version"]) != VERSION:
                    raise ValueError("Unknown source")
            continue
        if name not in files or not re.fullmatch(PATTERN, name):
            LOG.warning("Missing station %s", name)
            continue
        try:
            a = client.get(URL + name, timeout=(10, 75))
            a.raise_for_status()
            valid, values = parse(site, a.content)
        except (ValueError, requests.RequestException) as exc:
            LOG.warning("Skipped %s %s", name, exc)
            continue
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f,
                valid=valid,
                values=values,
                source=name,
                version=VERSION,
                sha=hashlib.sha256(a.content).hexdigest(),
                wban=site["wban"],
            )
        path.with_suffix(".part").replace(path)
        count += 1
        LOG.info(
            "%s %d hours %d files", name, len(valid), len(list(dest.glob("*.npz")))
        )
        if limit and count >= limit:
            break
        time.sleep(0.6)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    acquire(args.folder, args.limit)
