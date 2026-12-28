"""National four-hour observation packet. The only permitted issue is 18Z."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_agent import footprint

LOG = logging.getLogger(__name__)
STAMP = "2026122818"
START = datetime(2026, 12, 28, 18, tzinfo=UTC)
END = START + timedelta(minutes=50)
VALID = tuple(START + timedelta(hours=h) for h in f.HOURS)
TIMES = tuple(START - timedelta(hours=h) for h in (2, 1, 0))
SHAPE = (1077, 1805)
COUNT = 1867520


def clock() -> datetime:
    now = datetime.now(UTC)
    if not START + timedelta(minutes=20) <= now < END:
        raise ValueError("Outside prospective national issue window")
    return now


def radar(path: Path, t: datetime, active: np.ndarray) -> tuple:
    if t not in TIMES:
        raise ValueError("Unexpected radar time")
    stamp = t.strftime("%Y%m%d%H")
    src = path / f"radar-{stamp}.npz"
    pin = f.hash_file(src)
    with np.load(src, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if str(z["stamp"]) != stamp or len(sites) < 65:
            raise ValueError("Insufficient or unmatched radar data")
        ends = []
        for s in sites.values():
            a, b = (datetime.fromisoformat(s[k]) for k in ("start", "end"))
            if not t - timedelta(minutes=10) <= a < b <= t + timedelta(minutes=10):
                raise ValueError("Radar crosses observation cutoff")
            ends.append(b)
        out = np.full((2, *SHAPE), np.nan, "f")
        for j, key in enumerate(footprint.LAYERS):
            v = z[key]
            if v.shape != (COUNT,) or np.isinf(v).any():
                raise ValueError("Unexpected radar geometry")
            out[j, active] = v
    if f.hash_file(src) != pin:
        raise ValueError("Input changed during packing")
    return np.pad(
        out, ((0, 0), (f.PAD, f.PAD), (f.PAD, f.PAD)), constant_values=np.nan
    ), {
        "hash": pin,
        "sites": len(sites),
        "latest": max(ends).isoformat(),
        "measured": [int(np.isfinite(v).sum()) for v in out],
    }


def make(home: Path, data: Path) -> str:
    from pipeline.plains import extended_grid as grid
    from scripts.fart_agent import packet

    clock()
    base = data / "plains/conus"
    cutoff = START + timedelta(minutes=25)
    active = grid.mask()
    if active.shape != SHAPE or active.sum() != COUNT:
        raise ValueError("Changed national extent")
    catalog = base / "sites.json"
    item = json.loads(catalog.read_bytes())
    stations = item["surface"]
    sites = packet.stations(stations)
    upper_sites = packet.stations(item["balloons"])
    source = {"catalog": f.hash_file(catalog), "terrain": f.hash_file(grid.ELEVATION)}
    z = footprint.fill_elevation(grid.terrain().astype("f"), active)
    frames = []
    surface = []
    gauges = []
    for t in TIMES:
        key = t.strftime("%Y%m%d%H")
        frame, source["radar-" + key] = radar(
            home.parent / "handoff-20261228/radar", t, active
        )
        frames.append(frame)
        path = base / "live/surface" / (key + ".npy")
        raw, source["asos-" + key] = packet.report(path, (len(sites), 16), cutoff)
        # The existing ASOS cache stores MSLP as a departure from 1000 hPa.
        a = raw[:, [0, 1, 2, 3, 6]].copy()
        a[:, :2] = (a[:, :2] - 32) / 1.8
        a[:, 2:4] = packet.winds(raw, sites, 1.609344)
        a[:, 4] += 1000
        a[[not x["asos"] for x in stations]] = np.nan
        gauge = raw[:, 8] * 25.4
        gauge[[not x["asos"] or not x["gauge"] for x in stations]] = np.nan
        if np.isfinite(a[:, 0]).sum() < 400:
            raise ValueError("Insufficient station observations")
        surface.append(a)
        gauges.append(gauge)
    upper, source["bal-2026122812"] = packet.report(
        base / "live/balloons/2026122812.npy", (len(upper_sites), 8, 5), cutoff
    )
    levels = upper[:, :4].copy()
    levels[:, :, 2:4] = packet.winds(levels, upper_sites, 1.852)
    levels[~(levels[:, :, 4] > upper_sites[:, 2, None])] = np.nan
    if (
        not np.isfinite(sites).all()
        or not np.isfinite(upper_sites).all()
        or np.isfinite(levels[:, 3, 0]).sum() < 35
    ):
        raise ValueError("Invalid geography or insufficient upper air")
    fields = {
        "active": active,
        "terrain": z,
        "station": sites,
        "sounding": upper_sites,
        "surface": np.stack(surface),
        "gauges": np.stack(gauges),
        "levels": levels,
        "radar": np.stack(frames),
    }
    sig = f.arrays(home / "observed.npz", fields)
    when = clock()
    return f.record(
        home / "observed.json",
        {
            "issue": STAMP,
            "source": source,
            "packet": sig,
            "time": when.isoformat(),
            "maker": f.hash_file(Path(__file__)),
            "reports": [int(np.isfinite(row[:, 0]).sum()) for row in surface],
            "upper": int(np.isfinite(levels[:, 3, 0]).sum()),
        },
    )


def read(home: Path, pin: str) -> dict:
    info = f.check(home / "observed.json", pin)
    path = home / "observed.npz"
    if (
        info["issue"] != STAMP
        or f.hash_file(path) != info["packet"]
        or info["maker"] != f.hash_file(Path(__file__))
        or not START <= datetime.fromisoformat(info["time"]) < END
    ):
        raise ValueError("Different national issue")
    with np.load(path, allow_pickle=False) as v:
        z = dict(v)
    if set(z) != {
        "active",
        "terrain",
        "station",
        "sounding",
        "surface",
        "gauges",
        "levels",
        "radar",
    }:
        raise ValueError("Unexpected weather field")
    if (
        z["active"].shape != SHAPE
        or z["active"].sum() != COUNT
        or z["active"].dtype != bool
    ):
        raise ValueError("Different footprint")
    return z


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    LOG.info("Observation packet %s", make(**vars(p.parse_args())))
