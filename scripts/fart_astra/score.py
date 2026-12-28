"""Weather verification only. Does not import or execute a forecast program."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import grids
from scripts.fart_agent import evaluate as metrics
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as national
from scripts.fart_astra import audit
from scripts.fart_astra import observations as sensors
from scripts.fart_astra import reference as ref

LOG = logging.getLogger(__name__)
CONTROL = "fc0b80bf6b0f0bdd13087f8a92a057f88026f4b1ff53111a088aecd7052dbf6d"
NAMES = ("r29a", "astra")
START = datetime.strptime(audit.ISSUE, sensors.LEX).replace(tzinfo=UTC)
UNIT = {
    "temp": "C",
    "dew": "C",
    "speed": "m/s",
    "gust": "m/s",
    "mslp": "hPa",
    "rain": "mm",
    "qpf": "mm",
}


def frozen(dest: Path) -> tuple:
    ref.proof(dest)
    item = f.check(dest / "reference.json", CONTROL)
    if (
        item["seal"] != ref.GATE
        or item["issue"] != audit.ISSUE
        or item["release"] != ref.R29A
    ):
        raise ValueError("Different release")
    files = {
        p: s
        for s, p in (x.split("  ") for x in (dest / "sha256").read_text().splitlines())
    }
    path = dest / "reference"
    for n, v in item["files"].items():
        if f.hash_file(path / audit.ISSUE / n) != v:
            raise ValueError("Archived control changed")
    return files, grids.Reader(path, audit.ISSUE)


def indices(path: Path, identity: str) -> tuple:
    if f.hash_file(path) != identity:
        raise ValueError("Changed ASOS catalog")
    sites = json.loads(path.read_text())["surface"]
    lon, lat = np.array([(q["lon"], q["lat"]) for q in sites]).T
    x, y = grid.transform().transform(lon, lat)
    i, j = (
        np.floor((grid.TOP - y) / grid.SPACING).astype(int),
        np.floor((x - grid.LEFT) / grid.SPACING).astype(int),
    )
    ids = np.flatnonzero(
        np.array([z["asos"] for z in sites])
        & (i >= 0)
        & (j >= 0)
        & (i < grid.HEIGHT)
        & (j < grid.WIDTH)
    )
    inside = grid.indices()[i[ids], j[ids]] >= 0
    ids = ids[inside]
    return (
        ids,
        grid.indices()[i[ids], j[ids]],
        np.array([bool(sites[k]["gauge"]) for k in ids]),
    )


def surface(z: np.ndarray, gauges: np.ndarray) -> dict:
    z = z.astype("d")
    return {
        "temp": (z[:, 0] - 32) / 1.8,
        "dew": (z[:, 1] - 32) / 1.8,
        "speed": z[:, 4] * 0.44704,
        "gust": z[:, 5] * 0.44704,
        "mslp": z[:, 6] + 1000,
        "rain": np.where(gauges, np.round(z[:, 8], 2) * 25.4, np.nan),
    }


def convert(k: str, x: np.ndarray) -> np.ndarray:
    if k in ("speed", "gust"):
        return x * 0.44704
    if k in ("rain", "qpf", "kuchera", "snow10"):
        return x * 25.4
    if k in ("temp", "dew"):
        return (x - 32) / 1.8
    return x


def one(
    lab: Path,
    files: dict,
    r: grids.Reader,
    h: int,
    idx: tuple,
    radar: Path,
    station: Path,
    *,
    start: datetime = START,
) -> tuple:
    if (
        start.tzinfo != UTC
        or start.strftime(sensors.LEX) != r.folder.name
        or start.minute
        or start.second
        or start.microsecond
    ):
        raise ValueError("Forecast reference clock mismatch")
    at = start + timedelta(hours=h)
    if not 1 <= h <= 84 or datetime.now(UTC) < at + timedelta(minutes=20):
        raise ValueError("Verification time not reached")
    ids, calc, valid = idx
    name = f"out/f{h:03}.npz"
    if f.hash_file(lab / name) != files[name]:
        raise ValueError("Unmatched delivery")
    mask = grid.mask()
    keys = [k for k in ref.ECHO if h in r.hours[ref.ECHO[k]]]
    a = audit.take(
        lab / name,
        mask,
        ["u", "v", "temp", "dew", "rain", "qpf", "mslp", "gust", *keys],
    )
    a["speed"] = np.hypot(a["u"], a["v"])
    src = station / (at.strftime(sensors.LEX) + ".npy")
    sig = f.hash_file(src)
    z = np.load(src, allow_pickle=False)
    if sig != f.hash_file(src):
        raise ValueError("Updating report")
    obs = surface(z[ids], valid)
    curves = {
        "observed": obs,
        "astra": {k: a[k][calc].astype("d") for k in UNIT},
        "r29a": {k: convert(k, r._row(ref.MET[k], h)[calc]).astype("d") for k in UNIT},
    }
    record = {"time": at.isoformat(), "surface": sig}
    counts = {}
    if keys:
        sigs = {}
        truth = sensors.radar(radar, at, mask, sigs)
        record["radar"] = sigs
        for i, k in enumerate(keys):
            # A preliminary verification uses exactly the stored float32 radar values.
            with np.load(
                radar / f"radar-{at.strftime(sensors.LEX)}.npz", allow_pickle=False
            ) as z:
                actual = national.expand(mask, z[("composite", "km")[i]])
            if not np.array_equal(actual.astype(np.float16), truth[i], equal_nan=True):
                raise ValueError("Reopened observations differ")
            fcs = {
                "r29a": national.expand(mask, r._row(ref.ECHO[k], h), -32.0),
                "astra": national.expand(mask, a[k], -32.0),
            }
            counts[k] = {
                str(d): np.stack(
                    [metrics.cells(actual, fcs[name], d) for name in NAMES]
                )
                for d in metrics.THRESHOLDS
            }
    return record, counts, curves


def aggregate(frame: list[dict], weather: list[dict]) -> tuple:
    if not 1 <= len(frame) == len(weather) <= 84:
        raise ValueError("Invalid number of hours")
    radar = {}
    for k in ref.ECHO:
        hourly = [r[k] for r in frame if k in r]
        if not hourly:
            continue
        out = {}
        for d in ("5", "20", "35"):
            cnt = np.stack([h[d] for h in hourly])
            if not np.array_equal(cnt[:, 0, [0, 1, 6]], cnt[:, 1, [0, 1, 6]]):
                raise ValueError("Unpaired radar denominator")
            out[d] = {
                str(i + 1) if i < len(cnt) else "pooled": {
                    name: metrics.scores(v) for name, v in zip(NAMES, q, strict=True)
                }
                for i, q in enumerate([*cnt, cnt.sum(0)])
            }
        radar[k] = out
    station = {}
    for k, unit in UNIT.items():
        if k == "qpf":
            actual = np.cumsum([w["observed"]["rain"] for w in weather], axis=0)
        else:
            actual = np.stack([w["observed"][k] for w in weather])
        values = {"unit": unit}
        for name in NAMES:
            fc = np.stack([w[name][k] for w in weather])
            scores = {
                str(h + 1): metrics.summary(y, p)
                for h, (y, p) in enumerate(zip(actual, fc, strict=True))
            }
            if k != "qpf":
                scores["pooled"] = metrics.summary(actual, fc)
            values[name] = scores
        station[k] = values
    return radar, station


def run(
    home: Path, lab: Path, hours: int, tag: str, data: Path = Path("data/plains/conus")
) -> str:
    if not 1 <= hours <= 84 or tag not in ("provisional", "revised"):
        raise ValueError("Invalid scoring request")
    if tag == "revised" and datetime.now(UTC) < START + timedelta(
        hours=hours + 1, minutes=17
    ):
        raise ValueError("Station refresh still pending")
    files, r = frozen(home)
    scan = home.parents[1] / "handoff-20261228/radar"
    rec = f.check(lab.parent / "raw" / audit.ISSUE / "receipt.json", audit.OBS)
    idx = indices(data / "sites.json", rec["sources"]["catalog"])
    times, counts, weather = [], [], []
    for i in range(hours):
        moment, c, w = one(lab, files, r, i + 1, idx, scan, data / "live/surface")
        times.append(moment)
        counts.append(c)
        weather.append(w)
    radar, stations = aggregate(counts, weather)
    payload = {
        "seal": ref.GATE,
        "control": CONTROL,
        "tag": tag,
        "hours": hours,
        "scorer": f.hash_file(Path(__file__)),
        "sources": times,
        "radar": radar,
        "stations": stations,
    }
    return f.record(home / f"{tag}-{hours}.json", payload)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("lab", type=Path)
    p.add_argument("hours", type=int)
    p.add_argument("tag", choices=("provisional", "revised"))
    LOG.info("Paired score %s", run(**vars(p.parse_args())))
