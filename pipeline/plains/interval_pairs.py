"""Verify windows ending every six hours at snow observer locations."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .coverage import HORIZON
from .daily import hourly
from .domain import WIDTH
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import SURFACE_PROJECTION, Analysis
from .interval_reports import SNOW, reports
from .observations import instant
from .records import History
from .release import digest
from .training import TrainingBudget, parse_date, site_signature

LOG = logging.getLogger(__name__)
LEADS = np.arange(6, HORIZON + 1, 6)
BLOCK = 24 * 56
VERSION = 1
CASES = np.dtype(SNOW.descr + [("lead", "i2"), ("weather", "<f2", (6, 18))])


def intervals(
    model: Forecaster,
    grid: Analysis,
    correction: Calibration,
    elevation: np.ndarray,
    history: History,
    times: np.ndarray,
) -> np.ndarray:
    """Same hourly features as daily.Rolling, at the exact output cells."""
    leads = np.arange(1, HORIZON + 1)
    obs = history.inputs(times)
    surface, anchors = model.predict(obs, leads)
    valid = (times[:, None] + leads).ravel()
    data = grid.surface(surface.reshape(len(valid), *surface.shape[2:]), valid, elevation)
    forecast = correction.apply(constrain(data), np.tile(leads, len(times)), valid, grid.layout)
    aloft = interpolate_profiles(obs, anchors)[:, 1:, :, :3]
    upper = grid.aloft @ aloft.transpose(2, 0, 1, 3, 4).reshape(aloft.shape[2], -1)
    upper = upper.reshape(len(grid.elev), -1, 3, 5).transpose(1, 0, 2, 3)
    features = hourly(forecast, upper, grid.elev)
    return features.reshape(len(times), len(LEADS), 6, len(grid.elev), -1).transpose(0, 1, 3, 2, 4)


def generate(
    folder: Path,
    members: list[Path],
    calibration: Path,
    terrain: Path,
    start: int,
    end: int,
    selection: bool = False,
    softness: float = 0.40,
) -> None:
    model = Forecaster(members)
    correction = Calibration.load(calibration)
    elevation = np.load(terrain, allow_pickle=False)
    trained_until = max([correction.cutoff + 1, *(m["end"] for m in model.meta)])
    if (not selection and trained_until > start) or any(m["split"] > start for m in model.meta):
        raise ValueError("Overlapping forecast training")
    obs = reports(start, end)
    obs = obs[obs["end"] >= start + HORIZON]
    cells, locations = np.unique(obs["cell"], return_inverse=True)
    grid = Analysis(model.ids, np.divmod(cells, WIDTH), softness=softness)
    if correction.spatial:
        grid.layout.prepare(correction.spatial)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": VERSION,
        "start": start,
        "end": end,
        "selection": selection,
        "inventory": site_signature(),
        "members": [digest(p) for p in members],
        "calibration": digest(calibration),
        "terrain": digest(terrain),
        "trained_until": trained_until,
        "softness": softness,
        "projection": SURFACE_PROJECTION,
        "gauge_qc": [m.get("gauge_qc") for m in model.meta],
        "sites": np.unique(obs["site"]).tolist(),
    }
    manifest = folder / "cases.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Existing interval archive differs")
    manifest.write_text(json.dumps(meta))
    t = obs["end"][:, None] - LEADS[None]
    firsts = np.unique(t)
    if not len(t) or t.min() < start or obs["end"].max() >= end:
        raise ValueError("Malformed snow windows")
    LOG.info("%d sites, %d measurements paired to %d forecasts", len(cells), len(obs), len(firsts))
    budget = TrainingBudget()
    for offset in range(start, end, BLOCK):
        path = folder / f"{offset}.npy"
        if path.exists():
            continue
        stop = min(offset + BLOCK, end)
        ii, jj = np.where((t >= offset) & (t < stop))
        cases = np.empty(len(ii), CASES)
        for key in SNOW.names:
            cases[key] = obs[key][ii]
        cases["lead"] = LEADS[jj]
        stamps, tidx = np.unique(t[ii, jj], return_inverse=True)
        if len(stamps):
            history = History.load(offset - 48, stop - 1)
            for pos in range(0, len(stamps), 9):
                budget.yield_capacity()
                times = stamps[pos : pos + 9]
                packed = intervals(model, grid, correction, elevation, history, times)
                pick = (tidx >= pos) & (tidx < pos + len(times))
                cases["weather"][pick] = packed[tidx[pick] - pos, jj[pick], locations[ii[pick]]]
            del history
        if not np.isfinite(cases["weather"]).all():
            raise ValueError("Non-finite forecast for interval verification")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, cases)
        tmp.replace(path)
        LOG.info("%s %d forecasts %d pairs", instant(offset).date(), len(stamps), len(cases))


def load(folder: Path, selection: bool = False) -> tuple[dict, np.ndarray]:
    meta = json.loads((folder / "cases.json").read_text())
    if (
        meta["version"] != VERSION
        or meta["projection"] != SURFACE_PROJECTION
        or meta["inventory"] != site_signature()
        or bool(meta["selection"]) != selection
        or (not selection and meta["trained_until"] > meta["start"])
    ):
        raise ValueError("Incompatible six-hour archive")
    rows = []
    for t in range(meta["start"], meta["end"], BLOCK):
        batch = np.load(folder / f"{t}.npy", allow_pickle=False)
        issued = batch["end"] - batch["lead"]
        if (
            batch.dtype != CASES
            or not np.isin(batch["lead"], LEADS).all()
            or (issued < t).any()
            or (issued >= t + BLOCK).any()
            or (batch["end"] >= meta["end"]).any()
        ):
            raise ValueError("Invalid six-hour observations")
        rows.append(batch)
    return meta, np.concatenate(rows)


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
    generate(**vars(ap.parse_args()))
