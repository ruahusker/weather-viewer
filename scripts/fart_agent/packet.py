"""Package only the three measured radar times, ASOS and balloon reports and terrain.

The only archive read for radar is a dated volume mosaic. Forecast files,
learned weights and other observation products are outside this interface.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from pipeline.plains import extended_grid as grid
from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)


def select(frame: np.ndarray) -> tuple[int, int]:
    """Choose the most active well-covered square in the 16Z scan."""
    candidates = []
    for y in range(f.SIZE // 2, frame.shape[0] - f.SIZE // 2 + 1, 32):
        for x in range(f.SIZE // 2, frame.shape[1] - f.SIZE // 2 + 1, 32):
            a = frame[y - f.N // 2 : y + f.N // 2, x - f.N // 2 : x + f.N // 2]
            if np.isfinite(a).mean() >= 0.82:
                candidates.append((int((a >= 35).sum()), int((a >= 20).sum()), y, x))
    if not candidates:
        raise ValueError("No defensible selection")
    return max(candidates)[2:]


def stations(sites: list[dict]) -> np.ndarray:
    """Grid x, y, terrain, and components of unit true north in the map plane."""
    lon, lat, z = np.asarray([[v["lon"], v["lat"], v["z"]] for v in sites], dtype="d").T
    map_to = grid.transform()
    x, y = map_to.transform(lon, lat)
    xn, yn = map_to.transform(lon, lat + 0.001)
    scale = np.hypot(xn - x, yn - y)
    sx = (x - grid.LEFT) / grid.SPACING - 0.5 - f.window()[1].start
    sy = (grid.TOP - y) / grid.SPACING - 0.5 - f.window()[0].start
    return np.stack((sx, sy, z, (xn - x) / scale, (yn - y) / scale), axis=-1).astype(
        "f"
    )


def winds(x: np.ndarray, points: np.ndarray, factor: float) -> np.ndarray:
    """Rotate the observed earth-relative components into grid km/h, south positive."""
    u, v = np.moveaxis(x[..., 2:4], -1, 0)
    dx, dy = points[:, 3:].T
    if x.ndim == 3:
        dx, dy = dx[:, None], dy[:, None]
    return np.stack((factor * (dy * u + dx * v), factor * (dx * u - dy * v)), axis=-1)


def radar(source: Path, t: datetime) -> tuple[np.ndarray, dict]:
    stamp = t.strftime("%Y%m%d%H")
    p = source / f"radar-{stamp}.npz"
    with np.load(p, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if (
            str(z["stamp"]) != stamp
            or len(sites) < 65
            or str(z["stamp"]) > "2026122817"
            or str(z["stamp"]) < "2026122814"
        ):
            raise ValueError("Outside the permitted radar history")
        for site in sites.values():
            start, end = (datetime.fromisoformat(site[k]) for k in ("start", "end"))
            if not (
                t - timedelta(minutes=10) <= start < end <= t + timedelta(minutes=10)
            ):
                raise ValueError("Observation outside the scan window")
        full = np.full((2, grid.HEIGHT, grid.WIDTH), np.nan, dtype="f")
        full[:, grid.mask()] = np.stack([z["composite"], z["km"]])
    if stamp == f.DRESS and select(full[0]) != f.CENTER:
        raise ValueError("Selection mismatch")
    return full[(slice(None), *f.window())].copy(), {
        "source": f.hash_file(p),
        "sites": len(sites),
        "end": max(v["end"] for v in sites.values()),
    }


def report(path: Path, shape: tuple, latest: datetime) -> tuple[np.ndarray, str]:
    if datetime.fromtimestamp(path.stat().st_mtime, UTC) > latest:
        raise ValueError(f"Report refreshed too late for the example: {path.name}")
    sig = f.hash_file(path)
    data = np.load(path, allow_pickle=False)
    if data.shape != shape or np.isinf(data).any() or sig != f.hash_file(path):
        raise ValueError("Unexpected observations")
    return data, sig


def make(home: Path, stamp: str, data: Path) -> str:
    issue = f.initial(stamp)
    cutoff = issue + timedelta(minutes=25)
    if stamp == f.ISSUE and datetime.now(UTC) >= f.END:
        raise ValueError("The prospective issue window has closed")
    base = data / "plains/conus"
    path = base / "sites.json"
    sites = json.loads(path.read_bytes())
    src = {"catalog": f.hash_file(path), "terrain": f.hash_file(grid.ELEVATION)}
    station = stations(sites["surface"])
    sounding = stations(sites["balloons"])
    z = grid.terrain()[f.window()].copy()
    inside = grid.mask()[f.window()]
    if not np.array_equal(inside, np.isfinite(z)) or not inside[f.CORE].all():
        raise ValueError("Unrecognized terrain")
    # Only the outer halo reaches the slanted edge of the continental grid.
    nearest = distance_transform_edt(
        ~inside, return_distances=False, return_indices=True
    )
    z = z[tuple(nearest)]
    src["halo_extrapolated"] = int((~inside).sum())
    arrays = {"terrain": z, "station": station, "sounding": sounding}
    source = home.parent / "handoff-20261228/radar"
    frames = []
    reports = []
    gauges = []
    for lag in (2, 1, 0):
        t = issue - timedelta(hours=lag)
        key = t.strftime("%Y%m%d%H")
        frame, src["radar-" + key] = radar(source, t)
        frames.append(frame)
        p = base / "live/surface" / (key + ".npy")
        raw, src["surface-" + key] = report(p, (len(station), 16), cutoff)
        # Current observed temperature, dew point, wind components and MSLP.
        s = raw[:, [0, 1, 2, 3, 6]].copy()
        s[:, :2] = (s[:, :2] - 32) / 1.8
        s[:, 2:4] = winds(raw, station, 1.609344)
        s[:, 4] += 1000
        s[[not a["asos"] for a in sites["surface"]]] = np.nan
        reports.append(s)
        gauges.append(raw[:, 8] * 25.4)
    arrays.update(
        radar=np.stack(frames), surface=np.stack(reports), gauges=np.stack(gauges)
    )
    p = base / "live/balloons/2026122812.npy"
    upper, src["balloons-2026122812"] = report(p, (len(sounding), 8, 5), cutoff)
    upper = upper[:, :4].copy()
    upper[:, :, 2:4] = winds(upper, sounding, 1.852)
    upper[~(upper[:, :, 4] > sounding[:, 2, None])] = np.nan
    arrays["levels"] = upper
    if not all(np.isfinite(a).all() for a in (station, sounding)):
        raise ValueError("Missing station geography")
    counts = [int(np.isfinite(a[:, 0]).sum()) for a in reports]
    if min(counts) < 400 or np.isfinite(upper[:, 3, 0]).sum() < 35:
        raise ValueError("Insufficient station observations")
    LOG.info("Measured ASOS %s, 500 hPa %d", counts, np.isfinite(upper[:, 3, 0]).sum())
    rec = {
        "issue": stamp,
        "center": f.CENTER,
        "source": src,
        "maker": f.hash_file(Path(__file__)),
        "data": f.arrays(home / f"observed-{stamp}.npz", arrays),
    }
    return f.record(home / f"observed-{stamp}.json", rec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("stamp", choices=[f.ISSUE, f.DRESS])
    p.add_argument("--data", type=Path, default=Path("data"))
    LOG.info("Observations %s", make(**vars(p.parse_args())))
