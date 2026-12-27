"""Measure observation coverage, latency and data volume for a short ATMS pilot.

Read NOAA ATMS-SDR plus the corresponding geolocation file. No retrievals,
model fields or bias corrections. This program is independent of FART and
does not write to its data tree. Use the start time in UTC, allow for delayed
public availability and retain a local inventory for repeat measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import requests

if TYPE_CHECKING:
    import h5py

LOG = logging.getLogger(__name__)
MONIKER = {"n20": "j01", "n21": "j02"}
FOLDER = {"SATMS": "ATMS-SDR", "GATMO": "ATMS-SDR-GEO"}
KEY = re.compile(
    r"(SATMS|GATMO)_(j01|j02)_d(\d{8})_t(\d{7})_e(\d{7})_b(\d{5})_c(\d{20})_\w+_ops\.h5"
)
LOCAL = threading.local()
# The G-band beam center is shared by the five 183 GHz channels.
BANDS = (18, 19, 20, 21, 22)


@dataclass(frozen=True)
class Source:
    satellite: str
    path: str
    size: int
    etag: str
    start: datetime
    end: datetime
    created: datetime
    modified: datetime

    @property
    def identity(self) -> str:
        return Path(self.path).name.split("_c")[0][6:]

    @property
    def available(self) -> datetime:
        return max(self.end, self.created, self.modified)


def parse(satellite: str, record: dict) -> Source:
    key = record["key"]
    m = KEY.fullmatch(Path(key).name)
    if not m or m[2] != MONIKER[satellite]:
        raise ValueError("Not a supported ATMS file")

    def at(s: str) -> datetime:
        return datetime.strptime(s, "%Y%m%d%H%M%S%f").replace(tzinfo=UTC)

    a, b, c = at(m[3] + m[4]), at(m[3] + m[5]), at(m[7])
    if b < a:
        b += timedelta(days=1)
    if (
        key != a.strftime(FOLDER[m[1]] + "/%Y/%m/%d/") + Path(key).name
        or not 0 < (b - a).total_seconds() < 60
        or b > c
        or not 0 < int(record["size"]) < 2500000
    ):
        raise ValueError("Unexpected file timing or geometry")
    changed = datetime.fromisoformat(record["modified"])
    if changed.tzinfo is None:
        raise ValueError("Ambiguous public arrival timestamp")
    return Source(satellite, key, int(record["size"]), record["etag"], a, b, c, changed)


def download(satellite: str, key: str = "", **params: str) -> bytes:
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    uri = "https://noaa-nesdis-" + satellite + "-pds.s3.amazonaws.com/" + key
    for attempt in range(4):
        try:
            r = LOCAL.session.get(uri, params=params, timeout=(5, 15))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(0.3 * 2**attempt)
    raise ValueError("No satellite response")


def inventory(root: Path, sat: str, day: datetime, group: str) -> list[Source]:
    dest = root / (sat + "-" + group + "-" + day.strftime("%Y%m%d") + ".json")
    if not dest.exists():
        params = {"list-type": "2", "prefix": day.strftime(group + "/%Y/%m/%d/")}
        items = []
        while True:
            doc = ET.fromstring(download(sat, **params))
            for record in doc.findall("{*}Contents"):
                key = record.findtext("{*}Key")
                if not KEY.fullmatch(Path(key).name):
                    continue
                items.append(
                    {
                        "key": key,
                        "size": int(record.findtext("{*}Size")),
                        "etag": record.findtext("{*}ETag").strip('"'),
                        "modified": record.findtext("{*}LastModified"),
                    }
                )
            token = doc.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
        dest.with_suffix(".partial").write_text(json.dumps(items))
        dest.with_suffix(".partial").replace(dest)
    return [parse(sat, record) for record in json.loads(dest.read_bytes())]


def fetch(root: Path, item: Source) -> Path:
    dst = root / Path(item.path).name
    if not dst.exists():
        blob = download(item.satellite, item.path)
        if len(blob) != item.size:
            raise ValueError("Incomplete ATMS granule")
        dst.with_suffix(".partial").write_bytes(blob)
        dst.with_suffix(".partial").replace(dst)
    if dst.stat().st_size != item.size:
        raise ValueError("Truncated granule")
    return dst


def in_region(lat: np.ndarray, lon: np.ndarray, margin: float = 0.0) -> np.ndarray:
    return (
        (lat >= 22 - margin)
        & (lat <= 56 + margin)
        & (lon >= -160 - 2 * margin)
        & (lon <= -65 + 2 * margin)
    )


def file_string(f: h5py.Group, field: str) -> str:
    return f.attrs[field].item().decode().strip()


def decode(sdr: Path, geo: Path, source: Source) -> np.ndarray:
    import h5py

    with h5py.File(geo, "r") as g, h5py.File(sdr, "r") as s:
        a = g["All_Data/ATMS-SDR-GEO_All"]
        b = s["All_Data/ATMS-SDR_All"]
        expected = MONIKER[source.satellite].upper()
        if file_string(s, "N_GEO_Ref") != geo.name or any(
            file_string(f, "Platform_Short_Name") != expected for f in (s, g)
        ):
            raise ValueError("Wrong ATMS geolocation")
        si = s["Data_Products/ATMS-SDR/ATMS-SDR_Gran_0"]
        gi = g["Data_Products/ATMS-SDR-GEO/ATMS-SDR-GEO_Gran_0"]
        if file_string(si, "N_Granule_ID") != file_string(gi, "N_Granule_ID"):
            raise ValueError("Mismatched ATMS granule")
        lat, lon, angle = [
            a[k][...] for k in ("Latitude", "Longitude", "SatelliteZenithAngle")
        ]
        ok = (a["QF1_ATMSSDRGEO"][...] == 0) & (b["QF19_SCAN_ATMSSDR"][...] == 0)
        for i in (20, 21, 22):
            ok &= (b[f"QF{i}_ATMSSDR"][:, 17:22] == 0).all(1)
        raw = b["BrightnessTemperature"][:, :, 17:22]
        mult, offset = b["BrightnessTemperatureFactors"][...]
        temperature = raw.astype("f") * mult + offset
        if raw.shape != (12, 96, 5) or lat.shape != (12, 96) or ok.shape != (12,):
            raise ValueError("Unknown ATMS layout")
        valid = in_region(lat, lon) & ok[:, None] & (angle >= 0) & (angle <= 55.0)
        valid &= ((raw < 65528) & (temperature > 65) & (temperature < 330)).all(2)
        js, ks = np.nonzero(valid)
        return np.column_stack(
            (js, ks, lat[valid], lon[valid], angle[valid], temperature[valid])
        ).astype("f")


def observe(root: Path, sat: str, start: datetime, end: datetime, workers: int) -> dict:
    import h5py

    records = []
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        for group in FOLDER.values():
            records.extend(inventory(root, sat, day, group))
        day += timedelta(days=1)
    readings = {}
    geos = {}
    for item in sorted(records, key=lambda r: r.available, reverse=True):
        if not start <= item.start < end:
            continue
        if item.path.startswith("ATMS-SDR-GEO/"):
            geos[Path(item.path).name] = item
        else:
            readings[item.identity] = item
    candidates = sorted(
        {g.identity: g for g in geos.values() if g.identity in readings}.values(),
        key=lambda v: v.start,
    )
    if not candidates:
        raise ValueError("No paired ATMS granules")

    def nearby(pair: tuple[int, float]) -> tuple[int, bool]:
        i, margin = pair
        p = fetch(root, candidates[i])
        with h5py.File(p, "r") as f:
            g = f["All_Data/ATMS-SDR-GEO_All"]
            return i, bool(
                in_region(g["Latitude"][...], g["Longitude"][...], margin).any()
            )

    def extract(i: int) -> tuple[dict, np.ndarray]:
        sensor = readings[candidates[i].identity]
        p = fetch(root, sensor)
        with h5py.File(p, "r") as f:
            ref = geos.get(file_string(f, "N_GEO_Ref"))
        if ref is None or ref.identity != sensor.identity:
            raise ValueError(f"Unknown geolocation for {p.name}")
        q = fetch(root, ref)
        values = decode(p, q, sensor)
        report = {
            "sdr": p.name,
            "geo": q.name,
            "received": max(sensor.available, ref.available).isoformat(),
            "begin": sensor.start.isoformat(),
            "end": sensor.end.isoformat(),
            "bytes": p.stat().st_size + q.stat().st_size,
            "points": len(values),
            "sha256": [hashlib.sha256(d.read_bytes()).hexdigest() for d in (p, q)],
        }
        return report, values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Thin the initial geolocation search. An eight-file window spans
        # about four minutes. Retain both sides of a time gap as probes.
        n = len(candidates)
        probes = set(range(0, n, 8)) | {n - 1}
        for j in range(1, n):
            if (candidates[j].start - candidates[j - 1].end).total_seconds() > 10:
                probes.update((j - 1, j))
        LOG.info("%s %d paired files, %d geometry probes", sat, n, len(probes))
        region = set()
        for j, keep in pool.map(nearby, [(j, 11.0) for j in sorted(probes)]):
            if keep:
                region.update(range(max(j - 7, 0), min(j + 8, n)))
        selected = [
            j
            for j, keep in pool.map(nearby, [(j, 0.0) for j in sorted(region)])
            if keep
        ]
        LOG.info("%s %d near North America", sat, len(selected))
        entries = []
        samples = []
        for meta, points in pool.map(extract, selected):
            samples.append(
                np.column_stack((np.full(len(points), len(entries), dtype="f"), points))
            )
            entries.append(meta)
    out = {
        "satellite": sat,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "channels": BANDS,
        "columns": [
            "granule",
            "scan",
            "beam",
            "lat",
            "lon",
            "zenith",
            *[f"bt_{k}_K" for k in BANDS],
        ],
        "paired": n,
        "files": entries,
    }
    dest = root / (
        sat + "-" + start.strftime("%Y%m%d%H") + "-" + end.strftime("%Y%m%d%H") + ".npz"
    )
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f, points=np.vstack(samples), meta=json.dumps(out, allow_nan=False)
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info(
        "%s %d direct microwave locations", dest.name, sum(m["points"] for m in entries)
    )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("start")
    p.add_argument("--hours", type=int, choices=range(1, 49), default=24)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    p.add_argument("--satellite", nargs="+", choices=MONIKER, default=list(MONIKER))
    a = p.parse_args()
    start = datetime.strptime(a.start, "%Y%m%d%H").replace(tzinfo=UTC)
    end = start + timedelta(hours=a.hours)
    if end > datetime.now(UTC):
        raise ValueError("Incomplete measurement window")
    a.root.mkdir(parents=True, exist_ok=True)
    for satellite in a.satellite:
        observe(a.root, satellite, start, end, a.workers)


if __name__ == "__main__":
    main()
