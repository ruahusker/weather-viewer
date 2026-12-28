"""Launch radar motion, growth and clearing at 3 km, summarized to 12 km.

Archived Level III files may contain later sweeps. The only allowed indices here
are the two scans whose nominal times are launch minus 20 minutes and launch.
The measured outcomes used for training are independently processed Level II.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import motion
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center
from scripts.fart_unified import atmosphere, calendar, satellite, sweeps
from scripts.fart_unified import features as f

LOG = logging.getLogger(__name__)
SIZE = f.NATIVE
CHANNELS = (
    "coverage",
    "base",
    "echo5",
    "echo20",
    "echo35",
    "peak",
    "lagged20",
    "intensity_change",
    "growth",
    "cleared",
    "x",
    "y",
    "transport_coverage",
    "transport_dbz",
    "transport_20",
    "transport_35",
    "age",
)


@lru_cache(maxsize=200)
def raster(site: str, lon0: float, lat0: float) -> tuple:
    """Geodesic placement in the sweep's own north-up grid, without wrapping."""
    r, c = center(site)
    i, j = np.indices((SIZE, SIZE))
    lon, lat = grid.transform().transform(
        grid.LEFT + (j + c - SIZE // 2 + 0.5) * grid.SPACING,
        grid.TOP - (i + r - SIZE // 2 + 0.5) * grid.SPACING,
        direction="INVERSE",
    )
    phi, lam = np.deg2rad(lat), np.deg2rad(lon - lon0)
    origin = np.deg2rad(lat0)
    hav = (
        np.sin((phi - origin) / 2) ** 2
        + np.cos(phi) * np.cos(origin) * np.sin(lam / 2) ** 2
    )
    km = 12742 * np.arcsin(np.sqrt(hav))
    bearing = np.arctan2(
        np.sin(lam) * np.cos(phi),
        np.cos(origin) * np.sin(phi) - np.sin(origin) * np.cos(phi) * np.cos(lam),
    )
    row = np.floor(72 - km * np.cos(bearing) / 3).astype(int)
    col = np.floor(72 + km * np.sin(bearing) / 3).astype(int)
    use = (row >= 0) & (col >= 0) & (row < 144) & (col < 144) & (km >= 12) & (km <= 198)
    return row[use], col[use], use


def project(site: str, dbz: np.ndarray, xy: np.ndarray) -> np.ndarray:
    row, col, mask = raster(site, *map(float, xy))
    result = np.full((2, SIZE, SIZE), np.nan, "f")
    result[:, mask] = dbz[:, row, col]
    return result


def evidence(readings: np.ndarray, stamps: np.ndarray, h: int) -> np.ndarray:
    if readings.shape != (2, SIZE, SIZE) or stamps.shape != (2, 3) or not 1 <= h <= 60:
        raise ValueError("Bad launch input")
    times = stamps[:, 1:].mean(1)
    interval = float(times[1] - times[0]) / 60
    age = float(stamps[1, 0] - times[1]) / 3600
    if interval < 5 or interval > 35 or not 0 <= age <= 0.25:
        raise ValueError("Ineligible scan times")
    previous, latest = readings
    current = np.nan_to_num(latest).clip(0, 75)
    valid = np.isfinite(latest)
    flow = motion.velocity(previous, latest, minutes=interval)
    # Compare with the advected prior scan. Avoid counting a moving front as local formation.
    earlier = motion.projected(previous, flow, interval / 60)
    common = valid & np.isfinite(earlier)
    change = (current - np.nan_to_num(earlier).clip(0, 75)) * (20 / interval)
    if h <= 12:
        advected = motion.projected(latest, flow, float(h) + age)
        weight = min(1.0, (13 - h) / 5)
    else:
        advected = np.full_like(latest, np.nan)
        weight = 0.0
    observed = f.average(
        np.stack(
            [
                valid,
                current / 30,
                latest >= 5,
                latest >= 20,
                latest >= 35,
                previous >= 20,
                common * change / 20,
                common & (latest >= 20) & (earlier < 20),
                common & (latest < 20) & (earlier >= 20),
                -flow[..., 0] / 6,
                -flow[..., 1] / 6,
            ],
            -1,
        ).astype("f")
    )
    maximum = current.reshape(f.SIDE, f.STEP, f.SIDE, f.STEP).max((1, 3)) / 45
    moved = (
        f.average(
            np.stack(
                [
                    np.isfinite(advected),
                    np.nan_to_num(advected).clip(0, 75) / 30,
                    advected >= 20,
                    advected >= 35,
                ],
                axis=-1,
            ).astype("f")
        )
        * weight
    )
    return f.stack(
        [
            observed[..., :5],
            maximum,
            observed[..., 5:],
            moved,
            np.full_like(maximum, age * 4),
        ],
        CHANNELS,
    )


def data_for(path: Path, site: str, t: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        dbz, xy, stamps = sweeps.check(z, t, site)
    return project(site, dbz, xy), stamps


def process(job: tuple) -> tuple:
    root, group, t, links, method, version = job
    cv2.setNumThreads(1)
    dest = root / "unified" / group / version / f"{t}.npz"
    if shutil.disk_usage(root).free < 24 * 2**30:
        raise RuntimeError("Disk budget")
    values = np.zeros((len(links), f.SIDE, f.SIDE, len(CHANNELS)), np.float16)
    origin = []
    lookup = {}
    for i, (site, h, path) in enumerate(links):
        if path is None or not path.exists():
            origin.append("")
            continue
        if path not in lookup:
            lookup[path] = (data_for(path, site, t), digest(path))
        (radar, stamps), file = lookup[path]
        values[i] = evidence(radar, stamps, h)
        origin.append(file)
    sites = np.array([s for s, h, p in links])
    leads = np.array([h for s, h, p in links])
    if not dest.exists():
        with dest.with_suffix(".part").open("wb") as buf:
            np.savez_compressed(
                buf,
                issue=t,
                site=sites,
                lead=leads,
                method=method,
                features=values,
                sources=origin,
            )
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if (
            int(z["issue"]) != t
            or str(z["method"]) != method
            or not np.array_equal(z["features"], values)
            or not np.array_equal(z["site"], sites)
            or not np.array_equal(z["lead"], leads)
            or not np.array_equal(z["sources"], origin)
        ):
            raise ValueError("Launch sweeps changed")
    return t, len(links), sum(bool(p) for p in origin), digest(dest)


def build(root: Path, group: str, workers: int, version: str) -> None:
    """The short-only variant masks all sweeps outside each day's original launch."""
    if version not in ("initial", "radar"):
        raise ValueError("Wrong phase")
    dest = root / "unified" / group / version
    dest.mkdir(exist_ok=True, parents=True)
    method = freeze(
        dest / "method.json",
        {
            "group": group,
            "version": version,
            "code": digest(Path(__file__)),
            "channels": list(CHANNELS),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (f, sweeps, calendar, motion)
            },
        },
    )
    if group in satellite.PLANS:
        links = {
            t: [
                (s, h, calendar.launch_path(root, t, s) if version == "radar" else None)
                for s, h in rows
            ]
            for t, rows in atmosphere.roster(root, group).items()
        }
    else:
        links = {
            t: [
                (
                    x.radar,
                    x.lead,
                    x.sweeps(root) if version == "radar" or x.source_t == t else None,
                )
                for x in rows
            ]
            for t, rows in calendar.proposals().items()
            if rows[0].split == group
        }
    started = time.monotonic()
    total = 0
    present = 0
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(root, group, t, rows, method, version) for t, rows in links.items()]
        for i, (t, n, ok, mark) in enumerate(pool.map(process, jobs), 1):
            total += n
            present += ok
            files[str(t)] = mark
            if i == 1 or i % 200 == 0 or i == len(jobs):
                LOG.info(
                    "%s %d/%d, %d/%d available, %.1fs",
                    group,
                    i,
                    len(jobs),
                    present,
                    total,
                    time.monotonic() - started,
                )
    LOG.info(
        "%s %s %s",
        group,
        version,
        freeze(
            dest / "receipt.json",
            {"method": method, "total": total, "with_radar": present, "files": files},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", nargs="+", choices=("extra", "fit", "train", "development"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    p.add_argument("--version", choices=("initial", "radar"), required=True)
    a = p.parse_args()
    for g in a.group:
        build(a.root, g, a.workers, a.version)
