"""One-way HRRR scorecard for already decided FART forecasts.

Run in the separate verification directory. Never return an external field,
trained parameter or residual to the forecast project. Keep paired score
components, data coverage and audit metadata only. HRRR is never the truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import requests
from pyproj import Proj, Transformer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.fart_analysis import cell_metrics
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics

LOG = logging.getLogger(__name__)
CASES = "dde029bda52ba9ff167a4b953f89807510aa55c995d680bbca8336e1013db192"
NX = 1799
NY = 1059
ROOT = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
REGIONAL = Proj(
    proj="lcc", lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229.0
)
X0, Y0 = REGIONAL(-122.719528, 21.138123)
TO_GEO = Transformer.from_crs(5070, 4326, always_xy=True)
CHECKED = set()


def stamp(t: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=t)


@lru_cache(maxsize=1)
def client() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=3, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504)
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def interval(buf: bytes, init: datetime, h: int) -> tuple[int, int]:
    lines = [line.split(":") for line in buf.decode("ascii").splitlines() if line]
    found = []
    for row, following in pairwise(lines):
        if row[3:6] != ["REFC", "entire atmosphere", f"{h} hour fcst"]:
            continue
        if row[2] != init.strftime("d=%Y%m%d%H"):
            raise ValueError("Wrong archive initialization")
        found.append((int(row[1]), int(following[1]) - 1))
    if len(found) != 1 or not 0 <= found[0][0] < found[0][1] < found[0][0] + 14000000:
        raise ValueError("Missing or ambiguous composite reflectivity")
    return found[0]


def download(init: datetime, h: int) -> tuple:
    loc = f"{ROOT}/hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf{h:02d}.grib2"
    s = client()
    with s.get(loc + ".idx", timeout=(8, 20)) as r:
        r.raise_for_status()
        a, b = interval(r.content, init, h)
        idx = hashlib.sha256(r.content).hexdigest()
    with s.get(
        loc, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=(8, 35)
    ) as r:
        r.raise_for_status()
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
            f"bytes {a}-{b}/"
        ):
            raise ValueError("Byte range ignored")
        buf = r.content
        if (
            len(buf) != b - a + 1
            or buf[:4] != b"GRIB"
            or buf[-4:] != b"7777"
            or int.from_bytes(buf[8:16], "big") != len(buf)
        ):
            raise ValueError("Truncated composite")
        return buf, {
            "url": loc,
            "range": [a, b],
            "idx": idx,
            "field": hashlib.sha256(buf).hexdigest(),
            "etag": r.headers.get("ETag"),
        }


def decode(buf: bytes, init: datetime, h: int) -> tuple:
    import eccodes as e

    valid = init + timedelta(hours=h)
    g = e.codes_new_from_message(buf)
    try:
        fields = {
            "edition": 2,
            "centre": "kwbc",
            "discipline": 0,
            "parameterCategory": 16,
            "parameterNumber": 196,
            "typeOfLevel": "atmosphere",
            "shortName": "refc",
            "dataDate": int(init.strftime("%Y%m%d")),
            "dataTime": init.hour * 100,
            "startStep": h,
            "endStep": h,
            "validityDate": int(valid.strftime("%Y%m%d")),
            "validityTime": valid.hour * 100,
            "gridType": "lambert",
            "Nx": NX,
            "Ny": NY,
            "numberOfPoints": NX * NY,
            "DxInMetres": 3000,
            "DyInMetres": 3000,
            "latitudeOfFirstGridPointInDegrees": 21.138123,
            "longitudeOfFirstGridPointInDegrees": 237.280472,
            "Latin1InDegrees": 38.5,
            "Latin2InDegrees": 38.5,
            "LoVInDegrees": 262.5,
            "LaDInDegrees": 38.5,
            "scanningMode": 64,
            "radius": 6371229,
        }
        for name, expected in fields.items():
            received = e.codes_get(g, name)
            if received != expected:
                raise ValueError(f"Unmatched metadata {name} {received} vs {expected}")
        code = e.codes_get(g, "md5GridSection")
        if code not in CHECKED:
            ids = np.linspace(0, NX * NY - 1, 19, dtype=int)
            xx, yy = REGIONAL(
                e.codes_get_array(g, "longitudes")[ids],
                e.codes_get_array(g, "latitudes")[ids],
            )
            if (
                np.max(np.hypot(xx - X0 - ids % NX * 3000, yy - Y0 - ids // NX * 3000))
                > 2.0
            ):
                raise ValueError("Decoder and independent Lambert coordinates disagree")
            CHECKED.add(code)
        values = e.codes_get_values(g).reshape(NY, NX).astype("f")
        values[values == e.codes_get(g, "missingValue")] = np.nan
        if np.nanmax(values) > 110 or np.nanmin(values) < -150:
            raise ValueError("Unexpected reflectivity range")
        return values, code
    finally:
        e.codes_release(g)


@lru_cache(maxsize=128)
def locations(r: int, c: int) -> tuple:
    axis = np.arange(128) - 64
    x, y = np.meshgrid(
        -2820000 + 3000 * (axis + c + 0.5), 3336000 - 3000 * (axis + r + 0.5)
    )
    lon, lat = TO_GEO.transform(x, y)
    x, y = REGIONAL(lon, lat)
    i = np.rint((y - Y0) / 3000).astype(int)
    j = np.rint((x - X0) / 3000).astype(int)
    offset = np.hypot(x - X0 - 3000 * j, y - Y0 - 3000 * i)
    ok = (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
    if np.max(offset) > 2122:
        raise ValueError("Grid alignment")
    return np.clip(i, 0, NY - 1), np.clip(j, 0, NX - 1), ok, offset


def compare(z: dict, field: np.ndarray) -> dict:
    scores = []
    objects = []
    counts = []
    for loc, f, y in zip(z["centers"], z["fart"], z["radar"], strict=True):
        i, j, valid, offset = locations(*loc)
        x = field[i, j]
        keep = valid & np.isfinite(y) & np.isfinite(x) & np.isfinite(f)
        counts.append(
            [int(np.isfinite(y).sum()), int(keep.sum()), float(np.sum(offset[keep]))]
        )
        if keep.any():
            radar = np.where(keep, y, np.nan)
            pair = np.where(keep[None], np.stack([f, x]), -32.0)
            m = metrics.Match(radar, pair[0])
            scores.append(np.stack([m.score(a) for a in pair]))
            objects.append(cell_metrics.evaluate(radar, pair))
        else:
            scores.append(np.zeros((2, len(metrics.LEVELS), len(metrics.TOTALS))))
            objects.append(
                np.zeros(
                    (
                        2,
                        len(cell_metrics.LEVELS),
                        len(cell_metrics.RADII),
                        len(cell_metrics.FIELDS),
                    )
                )
            )
    return {
        "scores": np.stack(scores),
        "objects": np.stack(objects),
        "support": np.array(counts),
    }


def run_case(job: tuple) -> tuple:
    folder, key, pin, sig = job
    src = folder / "cases" / key
    target = folder / "results" / key
    if digest(src) != pin:
        raise ValueError("Changed scorecard sample")
    with np.load(src, allow_pickle=False) as z:
        t = int(z["time"])
        h = int(z["lead"])
        init = stamp(t)
        if key != f"{t}-{h:02d}.npz" or not 4 <= h <= (
            48 if init.hour % 6 == 0 else 18
        ):
            raise ValueError("Invalid forecast pair")
        if not target.exists():
            try:
                raw, info = download(init, h)
            except requests.HTTPError as error:
                if error.response.status_code == 404:
                    return key, "absent"
                raise
            field, code = decode(raw, init, h)
            result = compare(z, field)
            info["grid"] = code
            with target.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    info=json.dumps(info, sort_keys=True),
                    identity=sig,
                    source=pin,
                    time=t,
                    lead=h,
                    site=z["site"],
                    **result,
                )
            target.with_suffix(".part").replace(target)
        with np.load(target, allow_pickle=False) as q:
            if (
                str(q["identity"]) != sig
                or str(q["source"]) != pin
                or int(q["time"]) != t
                or int(q["lead"]) != h
                or not np.array_equal(q["site"], z["site"])
            ):
                raise ValueError("Wrong paired result")
    return key, digest(target)


def run(folder: Path, workers: int, limit: int) -> None:
    path = folder / "manifest.json"
    if digest(path) != CASES or folder.resolve().name != "fart-scorecard-20261227":
        raise ValueError("Use only the frozen comparison folder")
    (folder / "results").mkdir(exist_ok=True)
    sig = freeze(
        folder / "score-method.json",
        {
            "sample": CASES,
            "code": digest(Path(__file__)),
            "metrics": digest(Path(metrics.__file__)),
            "objects": digest(Path(cell_metrics.__file__)),
            "selection": "All scheduled matched hours. No time offsets. Nearest HRRR 3 km center to the FART 3 km grid, finite shared radar only.",
        },
    )
    items = sorted(json.loads(path.read_bytes())["files"].items())
    if limit:
        items = items[:limit]
    rec = {}
    stats = Counter()
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, (key, h) in enumerate(
            pool.map(run_case, [(folder, k, s, sig) for k, s in items]), 1
        ):
            rec[key] = h
            stats["missing" if h == "absent" else "paired"] += 1
            if i == 1 or i % 50 == 0 or i == len(items):
                LOG.info(
                    "%d/%d %.1fs %s",
                    i,
                    len(items),
                    time.monotonic() - start,
                    dict(stats),
                )
    if not limit:
        LOG.info(
            "Comparison receipt %s",
            freeze(folder / "receipt.json", {"method": sig, "files": rec}),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.folder, a.workers, a.limit)
