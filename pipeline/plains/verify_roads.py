"""Test the additional information from road air sensors with true input gaps.

Hide entire airport histories from the neural model and the adjustment.
Evaluate actual predictions at their map pixels. Hold the final test year
out of the adjustment fit and of these selection gates.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from . import hads, rwis
from .archive import catalog
from .calibration import Calibration
from .forecast import Forecaster, constrain
from .interpolation import SURFACE_PROJECTION, Analysis
from .observations import instant
from .records import History, target_ids
from .release import digest
from .road_adjustment import AIRPORTS, MAX_LEAD, Adjustment, Correction
from .train_roads import FOLDS, choose
from .training import TrainingBudget, parse_date
from .verification import station_pixels

LOG = logging.getLogger(__name__)


def replay(
    models: list[Path],
    terrain: Path,
    calibration: Path,
    roads: Adjustment,
    first: int,
    end: int,
    stride: int,
    selection: bool,
    roadside: Path | None = None,
) -> dict:
    predictor = Forecaster(models)
    cal = Calibration.load(calibration)
    if max(m["split"] for m in predictor.meta) > first:
        raise ValueError("RWIS period overlaps training")
    if selection:
        if roads.info["training_end"] > first or end > roads.info["selection_end"]:
            raise ValueError("Use the same road calibration period")
    elif (
        max(m["end"] for m in predictor.meta) > first
        or cal.cutoff >= first
        or roads.info["selection_end"] > first
    ):
        raise ValueError("RWIS evaluation overlaps selection")
    provenance = {
        "members": [digest(f) for f in models],
        "terrain": digest(terrain),
        "calibration": digest(calibration),
        "projection": SURFACE_PROJECTION,
    }
    if roads.rural != bool(roadside):
        raise ValueError("Rural readings must be tested against the selected roadside correction")
    prior = Adjustment.load(roadside) if roadside else None
    if prior:
        if prior.rural or prior.info["forecast"]["sources"] != provenance:
            raise ValueError("Incompatible roadside reference")
        provenance["roads"] = digest(roadside) if prior.gain.any() else None
    if not selection and roads.info["forecast"]["sources"] != provenance:
        raise ValueError("Different model for RWIS verification")
    coef = np.load(terrain, allow_pickle=False)
    network = catalog()["surface"]
    ids = target_ids(network, in_state=True)
    trials = np.arange(first + 48, end - 72, stride)
    metar = History.load(first, end - 1)
    readings = (hads if roads.rural else rwis).history(first, end)
    earlier = rwis.history(first, end) if prior else None
    split = np.array_split(np.random.default_rng(8491).permutation(ids), FOLDS)
    leads = np.arange(MAX_LEAD + 1)
    budget = TrainingBudget()
    errors, terms, hours = [], [], []
    for k, removed in enumerate(split):
        times = trials[k::FOLDS]
        grid = Analysis(predictor.ids, station_pixels(network, removed), upper=False)
        keep = np.setdiff1d(np.arange(len(AIRPORTS)), removed)
        for i in range(0, len(times), 12):
            budget.yield_capacity()
            t = times[i : i + 12]
            inputs = metar.inputs(t)
            inputs.surface[:, :, removed, :] = np.nan
            initial = inputs.surface[:, 0][:, keep]
            previous = inputs.surface[:, 1][:, keep] if roads.rural else None
            correction = Correction(
                roads,
                initial,
                readings[t - first],
                t,
                grid.layout.points,
                AIRPORTS[keep],
                previous,
            )
            valid = t[:, None] + leads
            raw, _ = predictor.predict(inputs, leads)
            field = grid.surface(raw.reshape(-1, *raw.shape[2:]), valid.ravel(), coef)
            baseline = cal.apply(
                constrain(field.reshape(len(t), len(leads), len(removed), -1)), leads, valid, grid.layout
            )
            if prior:
                road = Correction(prior, initial, earlier[t - first], t, grid.layout.points, AIRPORTS[keep])
                for j, h in enumerate(leads):
                    baseline[:, j] = road.apply(baseline[:, j], h)
            observed = metar.surface[(valid - first)[..., None], removed, :2].astype(np.float32)
            error = observed - baseline[..., :2]
            update = np.stack([roads.estimate(correction.features, h) for h in leads], axis=1)
            supported = np.abs(correction.features).max(-1) > 0.02
            errors.append(error.transpose(0, 2, 1, 3)[supported])
            terms.append(update.transpose(0, 2, 1, 3)[supported])
            hours.append(np.broadcast_to(t[:, None], supported.shape)[supported])
    err, change, times = map(np.concatenate, (errors, terms, hours))
    result = {}
    for h in leads:
        row = {}
        for j, name in enumerate(("temperature", "dewpoint")):
            good = np.isfinite(err[:, h, j])
            truth = err[good, h, j]
            shift = change[good, h, j]
            if len(truth) < 500:
                raise ValueError("Insufficient road verification")
            if selection:
                initial = float(roads.gain[h, j])
                gain = initial * choose(truth, shift, times[good])
                roads.gain[h, j] = min(gain, float(roads.gain[h - 1, j])) if h else gain
                shift *= roads.gain[h, j] / max(initial, 0.01)
            row[name] = {
                "pairs": len(truth),
                "base": float(np.mean(abs(truth))),
                "adjusted": float(np.mean(abs(truth - shift))),
                "gain": float(roads.gain[h, j]),
            }
        result[str(h)] = row
        LOG.info("F%02d omitted-station forecast %s", h, row)
    return {
        "first": instant(first).isoformat(),
        "end": instant(end).isoformat(),
        "attempted": len(trials),
        "selection": selection,
        "by_hour": result,
        "sources": provenance,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roads", type=Path)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--start", type=parse_date, required=True)
    ap.add_argument("--end", type=parse_date, required=True)
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--roadside", type=Path, help="Selected RWIS baseline for the rural check")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select", type=Path)
    mode.add_argument("--test", type=Path)
    args = ap.parse_args()
    model = Adjustment.load(args.roads)
    result = replay(
        args.models,
        args.terrain,
        args.calibration,
        model,
        args.start,
        args.end,
        args.stride,
        bool(args.select),
        args.roadside,
    )
    if args.select:
        model.info["forecast"] = result
        model.save(args.select)
        args.select.with_suffix(".json").write_text(json.dumps(model.info, allow_nan=False, indent=2))
    else:
        result["model"] = digest(args.roads)
        args.test.write_text(json.dumps(result, allow_nan=False, indent=2))
