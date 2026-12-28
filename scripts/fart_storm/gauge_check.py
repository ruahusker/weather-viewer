"""Cross-check radar misses against real, hourly 2025 US ASOS gauge reports.

For verification only. Gauge and radar data never enter the forecast. The
hourly amounts bracket rather than equal the time of a single radar scan.
Use physical station coordinates and disallow duplicate station-hours.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from pyproj import Geod

from pipeline.plains import extended_grid as grid
from pipeline.plains import observations, records
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, clock_replay, placement_run

LOG = logging.getLogger(__name__)
SURFACE = "4865262251903caf484940d4e4272b832b26513089d5a4fc23e847a34cd78f66"
CATALOG = "d070bafea5e362914a80fd6f4c26496700b613d697308e9d9caa17c488d47dc6"
START = observations.hour(datetime(2025, 1, 1, tzinfo=UTC))
COLS = (
    "hour",
    "station",
    "row",
    "lead",
    "k",
    "inch",
    "next_inch",
    "radar",
    "r29a",
    "zone",
    "local_radar",
    "local_r29a",
    "nearby",
    "tile",
    "pop",
    "rate",
    "p20",
    "network",
    "radar_distance_m",
)


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "gauge"


def positions(sites: list) -> tuple:
    """Use the equal-area 3 km cell containing each physical gauge."""
    ids = np.array(
        [
            i
            for i, a in enumerate(sites)
            if a["asos"] and a["gauge"] and a["country"] == "US"
        ]
    )
    coords = np.array([(sites[j]["lon"], sites[j]["lat"]) for j in ids])
    x, y = grid.transform().transform(*coords.T)
    return (
        ids,
        np.floor((grid.TOP - y) / grid.SPACING).astype(int),
        np.floor((x - grid.LEFT) / grid.SPACING).astype(int),
        coords,
    )


def surface() -> tuple:
    path = observations.PROCESSED / "surface-2025.npy"
    sites = records.catalog()["surface"]
    if (
        digest(path) != SURFACE
        or hashlib.sha256(json.dumps(sites, sort_keys=True).encode()).hexdigest()
        != CATALOG
        or observations.SURFACE[8] != "inch"
    ):
        raise ValueError("Changed ASOS archive")
    a = np.load(path, mmap_mode="r", allow_pickle=False)[: 365 * 24]
    valid = records.gauge_targets(a, START)
    return positions(sites), np.where(valid, a[:, :, 8], np.nan).astype("f")


def disk(array: np.ndarray, r: int, c: int, radius: int) -> float:
    """Peak finite value inside a nominal grid radius, censoring missing radar."""
    y0 = max(0, r - radius)
    x0 = max(0, c - radius)
    patch = array[y0 : r + radius + 1, x0 : c + radius + 1]
    i, j = np.indices(patch.shape)
    use = (i + y0 - r) ** 2 + (j + x0 - c) ** 2 <= radius**2
    return float(np.nanmax(patch[use]))


def sample(
    data: dict, wx: np.ndarray, t: int, locations: tuple, amount: np.ndarray
) -> np.ndarray:
    ids, rows, cols, coords = locations
    geod = Geod(ellps="GRS80")
    result = []
    for i, (r, c) in enumerate(data["at"]):
        dr = rows - r + 64
        dc = cols - c + 64
        for j in np.flatnonzero((dr >= 0) & (dr < 128) & (dc >= 0) & (dc < 128)):
            u, v = dr[j], dc[j]
            station = ids[j]
            _, _, distance = geod.inv(*coords[j], *ANTENNAS[data["site"][i]])
            for k in range(3):
                h = int(data["lead"][i]) + k
                ix = t + h - START
                if ix < 0 or ix + 1 >= len(amount):
                    raise ValueError("Outside 2025")
                radar = data["y"][i, k]
                a, b = amount[ix : ix + 2, station]
                if not (np.isfinite(radar[u, v]) and np.isfinite(a) and np.isfinite(b)):
                    continue
                x = data["base"][i, k]
                candidate = data["maps"][i, k, u, v] if "maps" in data else np.nan
                result.append(
                    [
                        t + h,
                        station,
                        i,
                        h,
                        k,
                        a,
                        b,
                        radar[u, v],
                        x[u, v],
                        data["zone"][i, k, u, v],
                        disk(radar, u, v, 3),
                        disk(x, u, v, 3),
                        disk(x, u, v, 11),
                        x.max(),
                        *wx[i, k, u, v, [0, 1, 12]],
                        candidate,
                        distance,
                    ]
                )
    return np.array(result, dtype="d").reshape(-1, len(COLS))


def closest(a: np.ndarray) -> np.ndarray:
    """One row per station-hour, even where two different triplets overlap."""
    order = np.lexsort((a[:, 2], a[:, -1], a[:, 1], a[:, 0]))
    _, indices = np.unique(a[order, :2], axis=0, return_index=True)
    return a[order[indices]]


def run(root: Path) -> None:
    cv2.setNumThreads(1)
    locations, amount = surface()
    info, files, arm = placement_run.inputs(root)
    wx = archive.complete(
        root, info, clock_replay.PLAN, "weather", clock_replay.WEATHER
    )
    dest = folder(root)
    dest.mkdir(exist_ok=True, parents=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "labels": placement_run.LABELS,
            "surface": SURFACE,
            "catalog": CATALOG,
            "columns": COLS,
            "gauge": records.GAUGE_QC,
            "pilot": placement_run.PILOT,
            "trace": placement_run.TRACE,
            "weather": clock_replay.WEATHER,
            "code": digest(Path(__file__)),
            "modules": {
                q.__name__: digest(Path(q.__file__))
                for q in (placement_run, records, observations, grid)
            },
        },
    )
    results = {}
    seen = set()
    duplicates = 0
    for t in cases.launches(info):
        f, _, _ = archive.check(root, info, clock_replay.PLAN, t, "weather", wx[str(t)])
        data = placement_run.read(info, files, arm, t)
        with np.load(f, allow_pickle=False) as z:
            full = sample(data, z["weather"], t, locations, amount)
        a = closest(full)
        duplicates += len(full) - len(a)
        for key in map(tuple, a[:, :2]):
            if key in seen:
                raise ValueError("Overlapping gauge-hours")
            seen.add(key)
        target = dest / f"{t}.npz"
        if not target.exists():
            with target.with_suffix(".part").open("xb") as stream:
                np.savez_compressed(stream, issue=t, method=method, gauges=a)
            target.with_suffix(".part").replace(target)
        with np.load(target, allow_pickle=False) as out:
            if (
                str(out["method"]) != method
                or int(out["issue"]) != t
                or not np.array_equal(out["gauges"], a, equal_nan=True)
            ):
                raise ValueError("Different ASOS join")
        results[str(t)] = digest(target)
    LOG.info(
        "ASOS %d unique matched hours %s",
        len(seen),
        freeze(
            dest / "receipt.json",
            {"method": method, "files": results, "duplicates": duplicates},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
