"""Matched, time-ordered Plains forecasts and independent balloon winds.

Create the full list first. Missing scans or radiosonde reports can remove a
case but cannot change the dates drawn for the experiment.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .air import AirBlend
from .archive import catalog
from .calibration import Calibration
from .columns import surface_anchor
from .domain import grid
from .doppler_data import PAIRS, sample
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import Analysis
from .layer_calibration import LayerCalibration
from .observations import hour
from .records import History
from .release import digest
from .training import TrainingBudget, parse_date, site_signature
from .verification import station_pixels
from .verify_columns import reference

LOG = logging.getLogger(__name__)


def build(
    year: int,
    paths: list[Path],
    air_path: Path,
    out: Path,
    layers: Path | None = None,
    terrain: Path | None = None,
    calibration: Path | None = None,
) -> None:
    """Predict only at analysis time and the forecast verification time."""
    model = Forecaster(paths)
    air = AirBlend.load(air_path)
    linked = LayerCalibration.load(layers) if layers else None
    if linked:
        if not (terrain and calibration):
            raise ValueError("Missing surface inputs for the pressure-level adjustment")
        elevation = np.load(terrain, allow_pickle=False)
        calib = Calibration.load(calibration)
        info = linked.info["source"]
        if (
            info["air"] != digest(air_path)
            or info["members"] != [digest(p) for p in paths]
            or info["terrain"] != digest(terrain)
            or info["calibration"] != digest(calibration)
        ):
            raise ValueError("Mismatched Doppler study and pressure-level inputs")
    sites = catalog()["balloons"]
    names = [s["id"] for s in sites]
    ids = np.array([names.index(name) for name in PAIRS.values()])
    first = parse_date(f"{year}-01-01")
    end = parse_date("2026-12-20" if year == 2026 else "2026-01-01")
    if any(m["split"] > first for m in model.meta):
        raise ValueError("Forecast training overlaps Doppler study")
    if year == 2026 and (
        any(m["end"] > first for m in model.meta)
        or air.info["source"]["end"] > first
        or (linked and linked.info["end"] > first)
    ):
        raise ValueError("Wind selection overlaps Doppler study")
    series = History.load(first, end - 1)
    # Restrict comparisons to high-quality measured levels on complete flights.
    observed = reference([sites[j] for j in ids], first, end - 1)["level_vector_kt"]
    y = series.upper[:, ids, :, :][:, :, :3, 2:4]
    y = np.where(np.isfinite(observed[:, :, :3]), y, np.nan)
    cells = station_pixels(sites, ids)
    points = np.column_stack([a[cells] for a in grid()])
    analysis = Analysis(model.ids, cells)
    cases = sample(year)
    sensor = np.array([s for s, _, _ in cases])
    index = np.array([list(PAIRS).index(s) for s in sensor])
    times = np.array([hour(t) for _, t, _ in cases])
    leads = np.array([h for _, _, h in cases])
    if np.max(times + leads) >= end or ((times + leads) % 12).any():
        raise ValueError("Invalid launch timing")
    truth = y[(times + leads - first) // 12, index]
    predictions = []
    estimates = []
    budget = TrainingBudget()
    for i in range(0, len(cases), 16):
        budget.yield_capacity()
        subset = slice(i, i + 16)
        window = series.inputs(times[subset])
        lead = leads[subset]
        surface, anchors = model.predict(window, lead[:, None])
        upper = interpolate_profiles(window, air.predict(window, anchors))
        batch = np.arange(len(upper))
        forecast = upper[batch, lead]
        predictions.append(np.stack([upper[:, 0, :, :3, 2:], forecast[:, :, :3, 2:]], axis=1))
        pressure = np.einsum("ij,bjlc->bilc", analysis.aloft.toarray(), forecast)
        if linked:
            valid = times[subset] + lead
            grid_values = analysis.surface(surface[:, 0], valid, elevation)
            corrected = calib.apply(constrain(grid_values), lead, valid, analysis.layout)
            packed = pressure.reshape(-1, 8, 5)
            ground = surface_anchor(
                corrected.reshape(-1, corrected.shape[-1]), np.tile(analysis.elev, len(batch)), packed
            )
            linked.reconcile(ground, packed, np.repeat(valid, len(ids)), np.repeat(lead, len(ids)))
            pressure = packed.reshape(pressure.shape)
        estimates.append(pressure[batch, index[subset], :3, 2:])
        if i % 320 == 0:
            LOG.info("%d/%d Doppler starts", i, len(cases))
    anchors = np.concatenate(predictions)
    prior = np.concatenate(estimates)
    metadata = {
        "year": year,
        "members": [digest(p) for p in paths],
        "air": digest(air_path),
        "inventory": site_signature(),
    }
    if layers:
        metadata["layers"] = digest(layers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            truth=truth,
            sensor=sensor,
            start=times,
            leads=leads,
            index=index,
            locations=points[index],
            forecast=prior,
            anchors=anchors,
            metadata=json.dumps(metadata),
        )
    out.with_suffix(".tmp").replace(out)
    LOG.info("Wrote %s", out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("year", type=int, choices=(2025, 2026))
    ap.add_argument("out", type=Path)
    ap.add_argument("members", type=Path, nargs="+")
    ap.add_argument("--air", type=Path, required=True)
    ap.add_argument("--layers", type=Path)
    ap.add_argument("--terrain", type=Path)
    ap.add_argument("--calibration", type=Path)
    args = ap.parse_args()
    build(args.year, args.members, args.air, args.out, args.layers, args.terrain, args.calibration)
