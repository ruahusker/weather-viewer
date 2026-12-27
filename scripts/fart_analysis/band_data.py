"""Historical CONUS rain-band learning data from gauges, METAR and balloons.

All predictors are observed values available as of the launch. Outcomes are
raw reports in the NEXT three hours. Each target only enters a training loss
once it falls entirely in the training split. Grid coordinates are the same
equal-area system as FART. The grid extends north to retain Canadian reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from pipeline.plains import extended_grid as grid
from pipeline.plains import records
from pipeline.plains.archive import catalog
from pipeline.plains.observations import BALLOON_LAG, hour
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)
SHAPE = (40, 48)
SIZE = 40
OFFSET = (-340, -40)
SFC = 22
SONDE = 42
NAMES = ("weather", "inch01", "inch10", "thunder", "snow", "low_cloud")
YCOUNT = len(NAMES)
YEARS = tuple(range(2014, 2025))
LAGS = (0, 3, 6, 12)
CENTERS = np.arange(2, 60, 3)
AIR = np.array([0, 1, 2, 3, 5, 6])
TEMPERATURE = np.array([10, 6, -2, -18, -42, -51], "f")
HEIGHT = np.array([750, 1500, 3030, 5600, 9220, 10450], "f")


def clocks(launch: np.ndarray) -> tuple:
    surface = launch[:, None] - LAGS
    flights = ((launch - BALLOON_LAG) // 12 * 12)[:, None] - [0, 12]
    return surface, flights


def positions(sites: list[dict]) -> np.ndarray:
    lon, lat, _ = records.coordinates(sites).T
    x, y = grid.transform().transform(lon, lat)
    i = (grid.TOP - y) / grid.SPACING - 0.5
    j = (x - grid.LEFT) / grid.SPACING - 0.5
    return (np.column_stack((i, j)) - OFFSET) / SIZE


def mesh() -> np.ndarray:
    return np.indices(SHAPE).reshape(2, -1).T


def stencils(pos: np.ndarray, sigma: float) -> csr_matrix:
    d, idx = cKDTree(pos).query(mesh(), k=8)
    w = np.exp(-0.5 * (d / sigma) ** 2).astype("f")
    w[d > 3 * sigma] = 0
    return csr_matrix(
        (w.ravel(), idx.ravel(), np.arange(0, w.size + 1, 8)), shape=(len(w), len(pos))
    )


def scatter(a: np.ndarray, m: csr_matrix) -> np.ndarray:
    x = a.transpose(1, 0, 2).reshape(a.shape[1], -1)
    return (m @ x).reshape(*SHAPE, len(a), a.shape[-1]).transpose(2, 0, 1, 3)


def combine(a: np.ndarray, m: csr_matrix) -> tuple:
    good = np.isfinite(a)
    count = scatter(good.astype("f"), m)
    total = scatter(np.where(good, a, 0.0).astype("f"), m)
    return total / np.maximum(count, 0.08), np.minimum(count, 1.0)


class Project:
    def __init__(self) -> None:
        s = catalog()
        self.sites = positions(s["surface"])
        self.z = records.coordinates(s["surface"])[:, 2]
        self.balloon = records.coordinates(s["balloons"])[:, 2]
        self.low = stencils(self.sites, 0.68)
        self.high = stencils(positions(s["balloons"]), 1.96)
        rc = np.rint(self.sites).astype("i4")
        if not ((rc >= 0) & (rc < SHAPE)).all():
            raise ValueError("Station lies outside rain grid")
        rows = np.ravel_multi_index(rc.T, SHAPE)
        n = len(self.sites)
        self.target = csr_matrix(
            (np.ones(n, "f"), (rows, np.arange(n))), shape=(np.prod(SHAPE), n)
        )

    def surface(self, raw: np.ndarray) -> np.ndarray:
        a = raw.astype("f")
        (
            t,
            d,
            u,
            v,
            speed,
            gust,
            p,
            alt,
            inch,
            sky,
            vis,
            ceil,
            wet,
            snow,
            ice,
            thunder,
        ) = np.moveaxis(a, -1, 0)
        z = np.broadcast_to(self.z, t.shape)
        pressure = np.where(np.isfinite(p), p, alt)
        q = np.stack(
            [
                (t - 55) / 25,
                (d - 40) / 25,
                (t - d - 10) / 12,
                u / 12,
                v / 12,
                speed / 14,
                (gust - speed) / 10,
                (pressure - 14) / 12,
                (alt - 14) / 12,
                np.log1p(100 * inch),
                (sky - 50) / 50,
                (10 - vis) / 5,
                (12 - ceil) / 9,
                wet * 2,
                snow * 3,
                ice * 4,
                thunder * 4,
                z / 1300,
            ],
            -1,
        )
        fields, confidence = combine(q, self.low)
        return (
            np.concatenate((fields, confidence[..., [0, 3, 7, 9]]), -1)
            .clip(-6, 6)
            .astype("f2")
        )

    def upper(self, raw: np.ndarray) -> np.ndarray:
        t, d, u, v, z = np.moveaxis(raw.astype("f")[:, :, AIR, :], -1, 0)
        active = (z > self.balloon[None, :, None]) & np.isfinite(t)
        q = np.stack(
            [
                (t - TEMPERATURE) / 15,
                (np.maximum(t - d, 0) - 10) / 15,
                u / 40,
                v / 40,
                (z - HEIGHT) / 225,
            ],
            -1,
        )
        values = np.where(active[..., None], q, np.nan).reshape(
            len(raw), len(self.balloon), -1
        )
        means, wt = combine(values, self.high)
        return (
            np.concatenate((means, wt[..., ::5], wt[..., 1::5]), -1)
            .clip(-6, 6)
            .astype("f2")
        )

    def labels(self, hours: np.ndarray, quality: np.ndarray) -> tuple:
        """Pool three verifying hours, excluding missing reports and unqualified gauges."""
        a = hours.astype("f")
        wet, inch, sky, ceil, storm, snow = [a[..., k] for k in (12, 8, 9, 11, 15, 13)]
        gauge = np.isfinite(inch) & quality
        terms = np.stack(
            [
                wet,
                np.where(gauge, inch >= 0.00999, np.nan),
                np.where(gauge, inch >= 0.0999, np.nan),
                storm,
                snow,
                np.where(np.isfinite(sky), ceil <= 2.0, np.nan),
            ],
            -1,
        )
        ok = np.isfinite(terms)
        counts = scatter(ok.sum(1).astype("f"), self.target)
        hits = scatter(np.where(ok, terms, 0.0).sum(1, dtype="f"), self.target)
        if np.any(hits > counts) or np.any(counts > 255):
            raise ValueError("Invalid outcome")
        return hits.astype("u1"), counts.astype("u1")


def save(folder: Path, name: str, a: np.ndarray) -> str:
    if not np.isfinite(a).all():
        raise ValueError("Invalid band input")
    f = folder / (name + ".npy")
    tmp = f.with_suffix(".part")
    with tmp.open("wb") as out:
        np.save(out, a, allow_pickle=False)
    tmp.replace(f)
    return digest(f)


def check(folder: Path) -> dict:
    meta = json.loads((folder / "receipt.json").read_text())
    if meta["program"] != digest(Path(__file__)) or any(
        digest(folder / (k + ".npy")) != v for k, v in meta["arrays"].items()
    ):
        raise ValueError("Changed pack")
    return meta


def prepare(year: int, root: Path) -> dict:
    if year not in (*YEARS, 2025):
        raise ValueError("No confirmation data")
    folder = root / "band" / str(year)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "receipt.json").is_file():
        return check(folder)
    g = Project()
    start, end = (hour(datetime(y, 1, 1, tzinfo=UTC)) for y in (year, year + 1))
    hist = records.History.load(start, end - 1)
    # Cycle the training hour across years. At each epoch we expose every
    # local solar time and every radiosonde age, including delayed soundings.
    ts = np.arange(start + year % 3, end - 3, 3, dtype="i8")
    qc = records.gauge_targets(hist.surface, start)
    n = len(ts)
    surface = np.empty((n, *SHAPE, SFC), "f2")
    upper = np.empty((len(hist.upper), *SHAPE, SONDE), "f2")
    hits = np.empty((n, *SHAPE, YCOUNT), "u1")
    count = np.empty_like(hits)
    for i in range(0, n, 32):
        sl = slice(i, i + 32)
        idx = ts[sl] - start
        surface[sl] = g.surface(hist.surface[idx])
        truth = idx[:, None] + [1, 2, 3]
        hits[sl], count[sl] = g.labels(hist.surface[truth], qc[truth])
    for j in range(0, len(upper), 24):
        upper[j : j + 24] = g.upper(hist.upper[j : j + 24])
    contents = {
        "times": ts,
        "low": surface,
        "high": upper,
        "hits": hits,
        "count": count,
    }
    meta = {
        "program": digest(Path(__file__)),
        "year": year,
        "start": start,
        "end": end,
        "arrays": {k: save(folder, k, v) for k, v in contents.items()},
        "case_times": n - 19 - 12,
        "reports": count.sum((0, 1, 2)).tolist(),
        "events": hits.sum((0, 1, 2)).tolist(),
    }
    freeze(folder / "receipt.json", meta)
    return meta


def run(root: Path, years: list[int], workers: int) -> None:
    start = time.monotonic()
    if shutil.disk_usage(root).free < 40 * 1024**3:
        raise RuntimeError("Storage margin")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(partial(prepare, root=root), years):
            LOG.info(
                "%s %s %s %.1fs",
                r["year"],
                r["case_times"],
                r["reports"][:2],
                time.monotonic() - start,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--years", type=int, nargs="+", default=[*YEARS, 2025], choices=(*YEARS, 2025)
    )
    p.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    a = p.parse_args()
    run(a.root, a.years, a.workers)
