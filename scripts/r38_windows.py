"""Time-filtered radar windows on the FART lattice, for private replays only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import Transformer

from pipeline.plains import extended_grid as eg
from pipeline.plains import pacific_refl
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.pacific_cloud import WEST

# Antenna centers on the national Albers lattice, with a 16-cell halo for V4.
CENTERS = {
    "LGX": (113, 235),
    "BHX": (347, 159),
    "MUX": (486, 189),
    "VBX": (581, 210),
    "NKX": (675, 293),
}
SIZE = 160
MISSING = -128
OBS = (slice(None), slice(16, -16), slice(16, -16))


def indices() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((SIZE, SIZE)) - SIZE // 2
    rows = np.stack([y + j for j, k in CENTERS.values()])
    cols = np.stack([x + k for j, k in CENTERS.values()])
    return rows, cols


def issue_hour(stamp: str) -> int:
    return int(
        datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp() // 3600
    )


def projected(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx, my = NeuralAtmosV2Grid().project(lon, lat)
    return mx - WEST[1].start, my - WEST[0].start


@lru_cache(maxsize=1)
def layout() -> tuple:
    r, c = indices()
    lon, lat = (a[r, c] for a in eg.grid())
    x, y = projected(lon, lat)
    if x.min() < 0 or y.min() < 0 or x.max() >= 150 or y.max() >= 128:
        raise ValueError("Short atmosphere window")
    return r, c, lon, lat, x, y, pacific_refl.ocean_grid()[r, c], eg.mask()[r, c]


@lru_cache(maxsize=24)
def antenna(i: int, lon0: float, lat0: float) -> tuple:
    lon, lat = layout()[2:4]
    to_sensor = Transformer.from_crs(
        4326, f"+proj=aeqd +lon_0={lon0} +lat_0={lat0} +datum=WGS84", always_xy=True
    )
    x, y = to_sensor.transform(lon[i], lat[i])
    radius = np.hypot(x, y) / 1000
    if radius[80, 80] > 10:
        raise ValueError("Incorrect antenna coordinates")
    # Rows point south in both NCR and the FART map. Retain native categories.
    cc = np.floor(64 + x / 3000).astype(int)
    rr = np.floor(64 - y / 3000).astype(int)
    ok = (rr >= 0) & (rr < 128) & (cc >= 0) & (cc < 128) & (radius <= 186)
    return rr.clip(0, 127), cc.clip(0, 127), radius.astype("f"), ok


@dataclass(frozen=True)
class Radar:
    dbz: np.ndarray
    ceiling: np.ndarray
    distance: np.ndarray
    times: np.ndarray


def _read(root: Path, stamp: str, leads: tuple[int, ...]) -> Radar:
    issue = issue_hour(stamp)
    shape = (len(leads), len(CENTERS))
    out = np.full((*shape, SIZE, SIZE), MISSING, np.int8)
    ceiling = np.zeros(shape, np.int8)
    distance = np.full(out.shape[1:], np.inf, np.float32)
    times = np.zeros(shape, np.int64)
    for i, site in enumerate(CENTERS):
        path = root / "ncr" / stamp / f"{site}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as f:
            index = np.array(leads) + 1
            if int(f["issue"]) != issue or not np.array_equal(f["leads"][index], leads):
                raise ValueError("Wrong radar time")
            starts = f["starts"][index]
            ends = f["ends"][index]
            valid = starts > 0
            cutoff = (issue + np.array(leads)) * 3600
            if np.any(
                valid & ((starts < cutoff - 1200) | (starts > ends) | (ends > cutoff))
            ):
                raise ValueError("Radar data past cutoff or too old")
            rr, cc, distance[i], ok = antenna(i, *map(float, f["coords"]))
            values = f["dbz"][index][:, rr, cc]
            ceiling[:, i] = f["ceiling"][index]
            times[:, i] = starts
            out[:, i] = np.where(ok[None] & valid[:, None, None], values, MISSING)
    return Radar(out, ceiling, distance, times)


def at_launch(root: Path, stamp: str) -> Radar:
    """Read exactly two observed frames. Independent of future scan availability."""
    return _read(root, stamp, (-1, 0))


def labels(root: Path, stamp: str) -> Radar:
    """Verification only. Include F00 to measure the first hour's transitions."""
    radar = _read(root, stamp, tuple(range(19)))
    valid = (layout()[6] > 0) & (radar.distance >= 24) & (radar.distance <= 135)
    radar.dbz[:, ~valid] = MISSING
    return radar
