"""Verify fixed temperature forecasts on the original limited station calendar.

Count paired valid-hour observations. Resample entire weeks of valid time,
retaining all model variants, stations, and lead times in each block.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import terrain_trials as trial
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.surface_pairs import Observations, confirm_reference, event
from scripts.fart_moisture.surface_scores import bounds, interval, records

LOG = logging.getLogger(__name__)


def summary(
    predicted: np.ndarray,
    actual: np.ndarray,
    blocks: tuple,
    mask: np.ndarray | None = None,
    probability: bool = False,
) -> dict:
    if predicted.shape != (*actual.shape, 3) or not np.isfinite(predicted).all():
        raise ValueError("Invalid paired forecasts")
    ok = np.isfinite(actual)
    if mask is not None:
        ok &= mask
    if not ok.any():
        return {}
    count = ok.sum(axis=1)
    err = np.where(ok[..., None], predicted - actual[..., None], 0.0)
    mse = (err * err).sum(1, dtype=float)
    num = mse if probability else np.abs(err).sum(1, dtype=float)
    metric, boot = interval(num, count, blocks)
    return {
        "n": int(count.sum()),
        "sites": int(ok.any(0).sum()),
        "metric": "Brier" if probability else "MAE",
        "error": metric.tolist(),
        "rmse": np.sqrt(mse.sum(0) / count.sum()).tolist(),
        "bias": (err.sum((0, 1), dtype=float) / count.sum()).tolist(),
        "gain": (metric[:2] - metric[2]).tolist(),
        "interval95": [bounds(boot[:, j] - boot[:, 2]) for j in range(2)],
        "better_sites": (
            num_by_site(err, 0, probability) > num_by_site(err, 2, probability)
        )
        .sum()
        .item(),
        "worse_sites": (
            num_by_site(err, 0, probability) < num_by_site(err, 2, probability)
        )
        .sum()
        .item(),
    }


def num_by_site(err: np.ndarray, j: int, prob: bool) -> np.ndarray:
    v = err[..., j]
    return np.sum(v * v if prob else np.abs(v), axis=0, dtype=float)


def measurements(stations: dict, valid: np.ndarray, crn: bool) -> np.ndarray:
    if crn:
        return confirm_reference(stations["reference"], valid)[..., [0, 1, 7, 12]]
    ids = np.asarray(stations["site_ids"])
    reports = Observations(2026, ids)
    i = valid - reports.start
    if min(i) < 0 or max(i) >= len(reports.data):
        raise ValueError("Outside verification archive")
    loc = (i[:, None], ids[None, :])
    out = np.empty((len(i), len(ids), 4), "f")
    out[..., :2] = reports.data[(*loc, slice(0, 2))]
    out[..., 3] = np.where(reports.gauge[loc], reports.data[(*loc, 8)], np.nan)
    out[..., 2] = event(out[..., 3])
    return out


def score(root: Path, digest: str) -> dict:
    src = root / "predictions.npz"
    folder = root / "positions.json"
    if (
        sha(src) != digest
        or sha(folder) != trial.LOCATIONS
        or sha(root / "candidate.json") != trial.LOCK
    ):
        raise ValueError("Forecast, stations or trial changed")
    sites = json.loads(folder.read_bytes())
    with np.load(src, allow_pickle=False) as f:
        if (
            bool(f["pilot"])
            or str(f["lock"]) != trial.LOCK
            or str(f["locations"]) != trial.LOCATIONS
            or str(f["code"]) != sha(Path(trial.__file__))
            or not np.array_equal(f["t"], trial.calendar())
            or not np.array_equal(f["leads"], trial.LEADS)
            or not np.array_equal(f["arms"], trial.ARMS)
            or not np.array_equal(f["columns"], trial.COLUMNS)
        ):
            raise ValueError("Unexpected forecast design")
        issue = f["t"]
        leads = np.broadcast_to(f["leads"], (len(issue), len(trial.LEADS))).ravel()
        valid = (issue[:, None] + f["leads"]).ravel()
        d = f["distance"]
        all_predictions = (
            f["forecast"]
            .reshape(len(valid), 3, len(d), len(trial.COLUMNS))
            .transpose(0, 2, 3, 1)
        )
    blocks = records(valid, draws=8000)
    n = len(sites["site_ids"])
    out = {
        "forecasts": digest,
        "code": sha(Path(trial.__file__)),
        "sites": trial.LOCATIONS,
        "selection": trial.LOCK,
        "issues": len(issue),
        "arms": trial.ARMS,
        "leads": trial.LEADS,
        "weeks": int(blocks[0].max() + 1),
    }
    for name, selection in [("CRN", slice(n, None)), ("ASOS", slice(None, n))]:
        truth = measurements(sites, valid, name == "CRN")
        a = all_predictions[:, selection]
        dist = d[selection]
        m = {}
        for j, label in enumerate(trial.COLUMNS):
            y = truth[..., 0 if j == 4 else j]
            t = a[..., j, :].copy()
            m[label] = summary(t, y, blocks, probability=(j == 2))
            if j:
                continue
            LOG.info("%s %s", name, m[label])
            groups = {
                "within_25": dist < 25,
                "25_to_50": (dist >= 25) & (dist < 50),
                "50_plus": dist >= 50,
                "hot": y >= 90,
                "cold": y <= 20,
                "freeze": np.abs(y - 32) <= 2,
            }
            if name == "CRN":
                groups.update({f"F{h:02d}": (leads == h)[:, None] for h in trial.LEADS})
                groups.update(
                    {
                        f"month_{k + 1}": (
                            valid.astype("datetime64[h]")
                            .astype("datetime64[M]")
                            .astype(int)
                            % 12
                            == k
                        )[:, None]
                        for k in range(12)
                    }
                )
            m["groups"] = {k: summary(t, y, blocks, mask) for k, mask in groups.items()}
        out[name] = m
        del truth
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    data = score(a.root, a.digest)
    (a.root / "results.json").write_text(
        json.dumps(data, indent=1, allow_nan=False) + "\n"
    )
