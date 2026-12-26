"""Offline diagnostic of FART humidity spread against matched balloon observations.

Use v2a anchors with and without the air companion. Evaluate each station
at observed launch time before any spatial interpolation. No inputs after issue.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import train_refl_gen as train
from pipeline.plains.air import AirBlend
from pipeline.plains.conditions import AirEnsembleCompanion
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.products import rh


def launches(
    year: int,
    ensemble: train.Forecaster,
    air: AirBlend,
    companion: AirEnsembleCompanion,
) -> dict:
    start = int(datetime(year, 1, 6, tzinfo=UTC).timestamp()) // 3600
    end = int(datetime(year, 12, 16, tzinfo=UTC).timestamp()) // 3600
    hist = train.History.load(start - 132, end)
    targets = np.arange(start, end, 12)
    levels = slice(1, 4)
    observed = hist.upper[targets // 12 - hist.start // 12, :, levels, :]
    elevation = train.coordinates(train.catalog()["balloons"])[:, 2, None]
    result = {}
    for leads in ((13,), (24, 36, 48, 60)):
        starts = np.arange(start - max(leads), end - min(leads), 12)
        outputs = []
        for b in range(0, len(starts), 24):
            w = hist.inputs(starts[b : b + 24])
            _, raw = ensemble.predict(w, np.array([min(leads)]))
            blend = companion.predict(w, raw, air)
            values = [
                interpolate_profiles(w, v)[:, leads, :, levels, :] for v in (raw, blend)
            ]
            outputs.append(np.stack(values, -1))
        predictions = np.concatenate(outputs)
        for j, lead in enumerate(leads):
            idx = (targets - lead - starts[0]) // 12
            assert np.array_equal(starts[idx] + lead, targets)
            pair = predictions[idx, j]
            above = (observed[..., 4] > elevation) & (
                pair[..., 4, :] > elevation[..., None]
            ).all(-1)
            truth = rh(observed[..., 0], observed[..., 1])
            forecasts = rh(pair[..., 0, :], pair[..., 1, :])
            for k, level in enumerate((850, 700, 500)):
                valid = (
                    above[..., k]
                    & np.isfinite(truth[..., k])
                    & np.isfinite(forecasts[..., k, :]).all(-1)
                )
                result[lead, level] = np.column_stack(
                    (truth[..., k][valid], forecasts[..., k, :][valid])
                )
    return result


def verify(dev: np.ndarray, test: np.ndarray) -> dict:
    truth = test[:, 0]
    event = truth >= 90
    score = {
        "n": len(test),
        "observed_mean": float(truth.mean()),
        "observed_90": float(event.mean()),
    }
    for i, name in enumerate(("anchors", "blended"), start=1):
        # Estimate a probability of near-saturation from the 2025 distribution
        # in 5-point bins. Shrink small bins toward the development event rate.
        bin_id = (dev[:, i] // 5).astype(int).clip(0, 19)
        events = dev[:, 0] >= 90
        p = (np.bincount(bin_id, weights=events, minlength=20) + 20 * events.mean()) / (
            np.bincount(bin_id, minlength=20) + 20
        )
        f = test[:, i]
        prob = p[(f // 5).astype(int).clip(0, 19)]
        score[name] = {
            "mean": float(f.mean()),
            "forecast_90": float(np.mean(f >= 90)),
            "average_when_observed_90": float(f[event].mean()),
            "median_when_observed_90": float(np.median(f[event])),
            "mae": float(np.mean(np.abs(f - truth))),
            "climatology_brier": float(np.mean((events.mean() - event) ** 2)),
            "calibrated_brier": float(np.mean((prob - event) ** 2)),
            "probabilities": p.tolist(),
        }
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ensemble = train.Forecaster(
        [train.RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)]
    )
    air = AirBlend.load(train.RELEASE_V2A / "air.pt")
    folder = Path("fart-air-v3")
    info = json.loads((folder / "manifest.json").read_text())
    companion = AirEnsembleCompanion(folder, info, {})
    development = launches(2025, ensemble, air, companion)
    evaluation = launches(2026, ensemble, air, companion)
    out = {
        f"F{lead}/{level}": verify(development[lead, level], data)
        for (lead, level), data in evaluation.items()
    }
    args.dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
