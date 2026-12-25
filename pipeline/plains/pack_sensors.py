"""Prepare station-centered radar observations and satellite features offline.

One file corresponds to one single-radar UTC day or one calibrated IR image.
No forecast labels enter any image descriptor. Reflectivity labels use the
nearest scan before verification and require several independent map cells.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .abi_history import FILES
from .archive import ROOT, catalog
from .domain import grid
from .imaging import THRESHOLDS, locations, radar, satellite
from .motion import velocity
from .observations import hour, instant
from .radar_history import HALF, STEP, TILES, chosen_site
from .records import target_ids
from .verification import station_pixels

LOG = logging.getLogger(__name__)
FEATURES = ROOT / "sensor_features" / "v2"


def context() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the same rendered cells as the forecaster and station verifier."""
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    cells = station_pixels(sites, ids)
    coords = np.column_stack([field[cells] for field in grid()])
    return ids, coords, locations(cells)


def geometry(center: np.ndarray, locations_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project grid coordinates onto the radar-centered equidistant tile."""
    lon, lat = np.radians(locations_deg.T)
    lon0, lat0 = np.radians(center)
    dlon = lon - lon0
    a = np.sin(0.5 * (lat - lat0)) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin(0.5 * dlon) ** 2
    distance = 12742 * np.arcsin(np.sqrt(a))
    az = np.arctan2(
        np.sin(dlon) * np.cos(lat), np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dlon)
    )
    points = distance[:, None] * np.column_stack((np.sin(az), -np.cos(az))) / STEP + (HALF - 0.5)
    # Avoid the center cone and long-range overshoot. Include the 20 km
    # neighborhood only if it lies entirely inside the sampled tile.
    ok = (distance >= 12) & (distance <= 175)
    return np.flatnonzero(ok), points[ok].astype(np.float32)


def nearby(dbz: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Third-highest return in 20 km, preserving the existing three-cell event definition."""
    out = np.empty((len(dbz), len(points), len(THRESHOLDS) + 1), np.int8)
    y, x = np.indices(dbz.shape[-2:])
    for i, (cx, cy) in enumerate(points):
        inside = ((x - cx) ** 2 + (y - cy) ** 2) * STEP**2 <= 20**2
        values = dbz[:, inside]
        if values.shape[1] < 100:
            raise ValueError("Incomplete echo neighborhood")
        third = np.partition(values, -3, axis=1)[:, -3]
        for j, threshold in enumerate(THRESHOLDS):
            out[:, i, j] = third >= threshold
        out[:, i, -1] = third
    return out


def pack_radar(path: Path, sites: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict:
    ids, coords, _ = sites
    day = datetime.strptime(path.name[:8], "%Y%m%d").replace(tzinfo=UTC)
    with np.load(path, allow_pickle=False) as src:
        times = src["times"]
        if not len(times):
            return {}
        dbz = src["dbz"]
        if str(src["site"]) != chosen_site(day.date()) or dbz.shape != (len(times), 2 * HALF, 2 * HALF):
            raise ValueError("Unexpected radar or geometry")
        indices, points = geometry(src["coords"], coords)
    valid, begin, produced = times.T
    if (
        np.any(np.diff(valid) <= 0)
        or np.any(valid < produced)
        or np.any(begin > produced)
        or np.any(valid - begin > 900)
        or np.any(valid < day.timestamp())
        or np.any(valid > day.timestamp() + 86400)
    ):
        raise ValueError("Radar timestamp out of bounds")
    target = np.flatnonzero(valid % 3600 == 0)
    echo = nearby(dbz[target], points)
    fields, starts = [], []
    for j in target:
        if j == 0:
            continue
        # For older examples use either the closest -20 min frame or the
        # previous hourly sweep. No fallback to future or interpolated scans.
        elapsed = float(begin[j] - begin[j - 1]) / 60
        if (valid[j] - valid[j - 1] not in (1200, 3600)) or not 9 <= elapsed <= 74:
            continue
        cur = dbz[j].astype(np.float32)
        flow = velocity(dbz[j - 1].astype(np.float32), cur, minutes=elapsed, width=45, smoothing=11.0)
        fields.append(radar(cur, flow, points, elapsed))
        starts.append(valid[j] // 3600)
    if not len(target):
        return {}
    data = {"ids": ids[indices], "at": valid[target] // 3600, "labels": echo}
    if fields:
        data.update(starts=np.array(starts), features=np.stack(fields).astype(np.float16))
    return data


def pack_ir(path: Path, sites: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict:
    ids, _, points = sites
    valid = datetime.strptime(path.stem, "%Y%m%d%H").replace(tzinfo=UTC)
    with np.load(path, allow_pickle=False) as src:
        if (
            int(src["nominal"]) != valid.timestamp()
            or not 0 <= (valid - datetime.fromisoformat(str(src["end"]))).total_seconds() < 1200
            or not str(src["key"]).startswith("ABI-L2-CMIPC/")
            or "M6C13_G" not in str(src["key"])
        ):
            raise ValueError("Unexpected IR channel or timestamp")
        data = src["ir"].astype(np.float32)
    data[data == -128] = np.nan
    return {
        "ids": ids,
        "starts": np.array([hour(valid)]),
        "features": satellite(data, points / 2).astype(np.float16),
    }


def pack(kind: str, start: int, end: int, limit: int | None = None) -> None:
    """Re-runnable as the archive grows. Never reuse a partial file."""
    folder = FEATURES / kind
    folder.mkdir(exist_ok=True, parents=True)
    first, last = [instant(t).strftime("%Y%m%d") for t in (start, end)]
    sites = context()
    source, extract = (TILES, pack_radar) if kind == "radar" else (FILES, pack_ir)
    paths = sorted(
        p for p in source.glob("*.npz") if first <= p.name[:8] < last and not (folder / p.name).is_file()
    )
    LOG.info("%d new %s feature files", len(paths), kind)
    for n, path in enumerate(paths[:limit], start=1):
        data = extract(path, sites)
        dest = folder / path.name
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as output:
            np.savez_compressed(output, **data)
        tmp.replace(dest)
        if n % 100 == 0 or n == len(paths):
            LOG.info("%s %d/%d", kind, n, len(paths))


if __name__ == "__main__":
    from .training import parse_date

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("radar", "satellite", "both"), default="both", nargs="?")
    ap.add_argument("--start", type=parse_date, default="2020-04-01")
    ap.add_argument("--end", type=parse_date, default="2027-01-01")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    for key in ("radar", "satellite") if args.kind == "both" else (args.kind,):
        pack(key, args.start, args.end, args.limit)
