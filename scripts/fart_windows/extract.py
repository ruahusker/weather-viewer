"""Reconstruct hourly and six-hour FART probabilities at the locked gauge cells.

Read only the terrain, station roster, observation-only FART drivers and
existing FART calibration. Verification weather is opened by a separate step.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import products
from scripts.fart_agent import files as f
from scripts.fart_analysis import drivers
from scripts.fart_moisture import points

LOG = logging.getLogger(__name__)
ROSTER = "f05dd4efadc288459d0a302ca9a01fc50988593a8128a3046039cd06f956a9a7"
DRIVERS = "aa1fd2392edfbd82e02b9ec0fbc6dc57d36b33574ac752a44a31dfbc02df5fc3"
SHAPE = (1077, 1805)
DOMAINS = (2025, 2026)


def home(root: Path) -> Path:
    return root / "unified/qc/windows"


def sites(root: Path) -> dict:
    roster = root / "unified/qc/astra/batch" / (ROSTER + ".json")
    record = f.check(roster, ROSTER)
    if (
        record["catalog"]
        != f.hash_file(Path("data/plains/conus/sites.json").resolve(strict=True))
        or len(record["station_ids"]) != 655
        or sum(record["gauges"]) != 645
    ):
        raise ValueError("Different station roster")
    return record


def dates(year: int, record: dict) -> np.ndarray:
    if year == 2026:
        values = sorted(map(int, record["issues"]))
        if len(set(values)) != 30:
            raise ValueError("Unexpected date count")
        return np.asarray(values, dtype=np.int64)
    if year == 2025:
        return drivers.issues(2025)
    raise ValueError("Use the development calendar or the preselected 30 dates")


def predict(root: Path, t: int, grid: points.SiteGrid) -> tuple:
    d = drivers.Driver.load(root, t)
    context = grid.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)
    hourly = []
    period = []
    for h in range(1, 61):
        _, _, (x, rain, _) = grid.prepare(
            context, t, h, d.surface[h], d.raw[h], d.air[h], True
        )
        hourly.append(np.stack([x[:, 10], np.clip(rain, 0, 8)]))
        if h >= 6:
            period.append(
                products.union_probability(
                    x[:, 17], np.stack([s[0] for s in hourly[-6:]])
                )
            )
    return np.stack(hourly), np.stack(period), d.obs[:, 8].astype("f")


def run(root: Path, year: int) -> str:
    f.check(root / "drivers.json", DRIVERS)
    roster = sites(root)
    days = dates(year, roster)
    folder = home(root) / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    rows, cols = np.unravel_index(roster["station_pixels"], SHAPE)
    grid = points.SiteGrid(
        points.Weights(), {"rows": rows.tolist(), "cols": cols.tolist()}
    )
    ids = roster["station_ids"]
    stamps = {}
    bundle = []
    for i, clock in enumerate(days):
        t = int(clock)
        source = drivers.archive(root, t)
        extra = root / "bridge" / f"{t}.npy"
        stamp = {
            "driver": f.hash_file(source),
            "bridge": f.hash_file(extra) if extra.is_file() else None,
        }
        hourly, six, now = predict(root, t, grid)
        if f.hash_file(source) != stamp["driver"]:
            raise ValueError("Driver changed while reading")
        if (
            hourly.shape != (60, 2, len(ids))
            or six.shape != (55, len(ids))
            or not np.isfinite(hourly).all()
            or not np.isfinite(six).all()
            or hourly.min() < 0
            or hourly[:, 0].max() > 1
            or six.min() < 0
            or six.max() > 1
        ):
            raise ValueError("Invalid probabilities")
        stamps[str(t)] = stamp
        bundle.append((hourly[:, 0], hourly[:, 1], six, now[ids]))
        if i % 12 == 0:
            LOG.info("Forecasts %d/%d", i + 1, len(days))
    values = {
        k: np.stack(v).astype("f")
        for k, v in zip(
            ("prob", "rate", "six", "launch"), zip(*bundle, strict=True), strict=True
        )
    }
    dest = folder / "forecasts.npz"
    sig = f.arrays(
        dest,
        {
            "issues": days,
            "ids": np.array(ids),
            "gauges": np.array(roster["gauges"], dtype=bool),
            **values,
        },
    )
    return f.record(
        folder / "forecasts.json",
        {
            "roster": ROSTER,
            "drivers": DRIVERS,
            "file": sig,
            "clocks": stamps,
            "source": f.hash_file(Path(__file__)),
            "year": year,
            "count": len(bundle),
            "grid": f.hash_file(Path(points.__file__)),
            "operational": False,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("year", type=int, choices=DOMAINS)
    LOG.info("Extract %s", run(**vars(p.parse_args())))
