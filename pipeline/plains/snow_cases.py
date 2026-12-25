"""Replay snow depth at the exact time and cell of each COOP report.

Recently received COOP coverage is lower than in the complete historical
archive. Randomly thin initialization reports without using target values.
Test both the full network and a reproducible sparse network.
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ground
from .archive import STATES
from .calibration import Calibration
from .coverage import HORIZON
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import SURFACE_PROJECTION, Analysis
from .observations import instant
from .records import FORECAST_HOURS, History
from .release import digest
from .snowpack import VERSION, Layout, PathFeatures, weather
from .training import TrainingBudget, parse_date, site_signature

LOG = logging.getLogger(__name__)
BLOCK = 24 * 28
WIDTH = 76
SAMPLE = np.dtype([("start", "<i4"), ("lead", "i2"), ("id", "<i2"), ("truth", "<f4"), ("x", "<f2", WIDTH)])


@lru_cache(maxsize=2)
def reports(year: int) -> np.ndarray:
    rows = np.concatenate(
        [ground.parse((ground.DIRECTORY / f"{s}_{year}.csv").read_bytes(), s) for s in STATES]
    )
    rows = rows[np.isfinite(rows["depth"])]
    rows.sort(order="time")
    return rows


def targets(first: int, last: int) -> np.ndarray:
    """Last is exclusive. The COOP files are organized by local date."""
    data = np.concatenate([reports(y) for y in range(instant(first - 12).year, instant(last - 1).year + 1)])
    data = data[(data["time"] >= first) & (data["time"] < last)]
    data.sort(order="time")
    return data


def pair(
    now: int,
    reports: np.ndarray,
    analysis: Analysis,
    surface: np.ndarray,
    profiles: np.ndarray,
    initial: np.ndarray,
    calib: Calibration,
    terrain: np.ndarray,
) -> np.ndarray:
    """Make only the predictions that have an independent observer target."""
    index, inverse = np.unique(reports["site"], return_inverse=True)
    grid = analysis.subset(index)
    valid = now + FORECAST_HOURS
    data = grid.surface(surface, valid, terrain)
    adjusted = calib.apply(constrain(data), FORECAST_HOURS, valid, grid.layout if calib.spatial else None)
    upper = profiles[:, :, :3]
    view = grid.aloft @ upper.transpose(1, 0, 2, 3).reshape(upper.shape[1], -1)
    view = view.reshape(len(index), HORIZON + 1, 3, 5).transpose(1, 0, 2, 3)
    predictors = weather(adjusted, view, grid.elev)
    path = PathFeatures(initial[index])
    rows = np.empty(len(reports), SAMPLE)
    rows["start"] = now
    rows["id"] = reports["site"]
    rows["lead"] = reports["time"] - now
    if np.any((rows["lead"] < 0) | (rows["lead"] > HORIZON)):
        raise ValueError("Invalid snow target time")
    for h in FORECAST_HOURS:
        keep = rows["lead"] == h
        features = path.append(int(h), predictors[h], inverse[keep])
        rows["x"][keep] = features
    rows["truth"] = reports["depth"]
    return rows


def build(
    folder: Path,
    members: list[Path],
    calibration: Path,
    terrain: Path,
    start: int,
    end: int,
    stride: int,
    mode: str,
    selection: bool = False,
    softness: float = 0.40,
) -> None:
    forecaster = Forecaster(members)
    correction = Calibration.load(calibration)
    coefs = np.load(terrain, allow_pickle=False)
    trained_until = max([correction.cutoff + 1, *(m["end"] for m in forecaster.meta)])
    if (not selection and start < trained_until) or any(m["split"] > start for m in forecaster.meta):
        raise ValueError("Snow case chronology changed")
    if end - start <= 48 + HORIZON or stride < 1 or (mode == "train" and selection):
        raise ValueError("Invalid snow sample")
    reg, pts, signature = ground.inventory()
    layout = Layout(pts)
    analysis = Analysis(forecaster.ids, tuple(np.array([s[2:4] for s in reg]).T), softness=softness)
    if correction.spatial:
        _ = analysis.layout
    folder.mkdir(exist_ok=True, parents=True)
    info = {
        "version": VERSION,
        "mode": mode,
        "ground": ground.VERSION,
        "sites": signature,
        "start": start,
        "end": end,
        "stride": stride,
        "selection": selection,
        "trained_until": trained_until,
        "gauge_qc": [m.get("gauge_qc") for m in forecaster.meta],
        "members": [digest(m) for m in members],
        "terrain": digest(terrain),
        "calibration": digest(calibration),
        "inventory": site_signature(),
        "projection": SURFACE_PROJECTION,
        "softness": softness,
    }
    manifest = folder / "cases.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise ValueError("Snow archive is for another network or period")
    manifest.write_text(json.dumps(info))
    budget = TrainingBudget()
    for first in range(start + 48, end - HORIZON, BLOCK):
        dest = folder / f"{first}.npy"
        if dest.exists():
            continue
        last = min(first + BLOCK, end - HORIZON)
        stamps = np.arange(first + (start + 48 - first) % stride, last, stride)
        if not len(stamps):
            continue
        labels = targets(first, last + HORIZON)
        index = labels["time"]
        observed = History.load(first - 48, last - 1)
        measurements = ground.fetch_hours(stamps)
        pieces = []
        for i in range(0, len(stamps), 6):
            now = stamps[i : i + 6]
            window = observed.inputs(now)
            data, upper = forecaster.predict(window)
            profiles = interpolate_profiles(window, upper)
            for j, t in enumerate(now):
                budget.yield_capacity()
                depth = ground.thin(measurements[i + j], t, mode)
                features = layout.initial(depth, window.surface[j], int(t))
                report = labels[np.searchsorted(index, t) : np.searchsorted(index, t + HORIZON + 1)]
                if len(report):
                    pieces.append(
                        pair(int(t), report, analysis, data[j], profiles[j], features, correction, coefs)
                    )
        output = np.concatenate(pieces)
        if not np.isfinite(output["x"]).all():
            raise ValueError("Incomplete snow predictors")
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f, output)
        tmp.replace(dest)
        LOG.info(
            "%s %d starts, %d depth observations and %d reporting at least one inch",
            instant(first).date(),
            len(stamps),
            len(output),
            int((output["truth"] >= 1).sum()),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("members", nargs="+", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--start", type=parse_date, required=True)
    ap.add_argument("--end", type=parse_date, required=True)
    ap.add_argument("--selection", action="store_true")
    ap.add_argument("--stride", type=int, default=11)
    ap.add_argument("--mode", choices=("train", "sparse", "full"), required=True)
    build(**vars(ap.parse_args()))
