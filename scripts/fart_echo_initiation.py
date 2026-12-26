"""Exploratory ranking test in late-forecast squares with zero simulated return.

Use a pre-existing model of coverage. The 90th percentile of its 2025 scores
defines the high-risk group at each lead. This does not create radar echoes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.score_fart_echo_physics import LEADS, THRESHOLDS, load, predict


def empty(z: dict, models: dict, threshold: int) -> tuple:
    """Return matched target fractions and estimates in otherwise clear squares."""
    mask = (z["pred"] < 5).all(-1)
    obs = (z["obs"] >= threshold).mean(2)
    odds = predict(z, models)[threshold]
    return obs[mask], {k: expit(odds[k][mask]) for k in ("control", "combined")}


def rank(dev: list, test: list, models: dict, threshold: int) -> dict:
    truth, climatology = [], []
    selected, estimated = {}, {}
    for h, d, t in zip(LEADS, dev, test):
        if h < 36:
            continue
        yd, pd = empty(d, models, threshold)
        y, p = empty(t, models, threshold)
        truth.append(y)
        climatology.append(np.full_like(y, yd.mean()))
        for k in pd:
            selected.setdefault(k, []).append(p[k] >= np.quantile(pd[k], 0.9))
            estimated.setdefault(k, []).append(p[k])
    y = np.concatenate(truth)
    error = np.mean((y - np.concatenate(climatology)) ** 2)
    result = {"squares": len(y), "mean_coverage": float(y.mean())}
    for k, v in selected.items():
        yes = np.concatenate(v)
        mse = np.mean((y - np.concatenate(estimated[k])) ** 2)
        result[k] = {
            "fraction_flagged": float(yes.mean()),
            "missed_cells_captured": float(y[yes].sum() / y.sum()),
            "coverage_in_flagged": float(y[yes].mean()),
            "coverage_elsewhere": float(y[~yes].mean()),
            "no_verifying_cell_in_flagged": float(np.mean(y[yes] == 0)),
            "fraction_skill_vs_constant": float(1 - mse / error),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    models = {int(k): v for k, v in json.loads(args.frozen.read_text()).items()}
    dev, test = load(args.directory, 2025), load(args.directory, 2026)
    result = {t: rank(dev, test, models, t) for t in THRESHOLDS}
    args.dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
