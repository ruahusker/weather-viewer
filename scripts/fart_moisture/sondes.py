"""Estimate forecast moisture uncertainty from matched above-ground balloon reports.

Fit conditional relative humidity error variance on actual launches. Evaluate
the contribution of ensemble spread separately. No upper air report after the
issue is an input to a grid prediction.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.products import LEVELS, rh
from pipeline.plains.records import BALLOON_LAG, coordinates, upper_history
from scripts.fart_moisture.archive import cases

LOG = logging.getLogger(__name__)


def pairs(root: Path, year: int) -> np.ndarray:
    dest = root / f"sonde-pairs-{year}.npy"
    if dest.is_file():
        return np.load(dest)
    jobs = cases(root, "main", year)
    start = min(j["issue"] for j in jobs)
    truth = upper_history(start, max(j["valid"] for j in jobs))
    z = coordinates(catalog()["balloons"])[:, 2, None]
    samples = []
    for j in jobs:
        hour = j["valid"] // 12 * 12
        h = hour - j["issue"]
        if h <= 0:
            raise ValueError("Missing future verification hour")
        index = hour // 12 - (j["issue"] - BALLOON_LAG) // 12 - 1
        outcome = truth[hour // 12 - start // 12, :, :5]
        with np.load(root / "stations" / f"{j['key']}.npz") as f:
            if not (
                j["issue"] == int(f["issue"]) and h in f["times"] and 0 <= index < 7
            ):
                raise ValueError("Incorrect pressure pairing")
            air = f["air"][index, :, :5]
            spread = f["spread"][index, :, :5]
        selected = (air[:, :, 4] > z) & (outcome[:, :, 4] > z)
        a = rh(air[:, :, 0], air[:, :, 1]) * 0.01
        b = rh(outcome[:, :, 0], outcome[:, :, 1]) * 0.01
        src = np.stack(
            np.broadcast_arrays(
                h,
                np.array(LEVELS[:5]),
                air[:, :, 0],
                a,
                spread[:, :, 0],
                spread[:, :, 1],
                b,
            ),
            axis=-1,
        )
        samples.append(src[selected & np.isfinite(src).all(axis=-1)])
    data = np.concatenate(samples)
    np.save(dest, data)
    return data


def matrix(x: np.ndarray, spread: bool) -> np.ndarray:
    h, p, t, r, s1, s2, _y = x.T
    tau = h / 60
    d = (p - 700) / 300
    temp = (t + 5) / 25
    f = [
        np.ones_like(p),
        r,
        r * r,
        d,
        d * d,
        temp,
        temp * temp,
        tau,
        tau * tau,
        temp * r,
        d * r,
        tau * r,
        tau * d,
        tau * temp,
    ]
    if spread:
        f.extend([s1, s2, s1 * s1, s2 * s2, s1 * r, s2 * r])
    return np.column_stack(f)


def fit(x: np.ndarray, spread: bool) -> np.ndarray:
    a = matrix(x, spread)
    err = x[:, -1] - x[:, 3]
    targets = np.stack((err, err**2, (x[:, -1] >= 0.9).astype(float)), axis=1)
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 2.0, a.T @ targets)


def skill(x: np.ndarray, coef: np.ndarray) -> dict:
    v = matrix(x, len(coef) > 14) @ coef
    err = x[:, -1] - x[:, 3]
    p = v[:, 2].clip(0, 1)
    return {
        "mean_error": float(err.mean()),
        "rmse": float((err @ err / len(err)) ** 0.5),
        "sigma_error": float(((v[:, 1] - err**2) ** 2).mean()),
        "brier90": float(((p - (x[:, -1] >= 0.9)) ** 2).mean()),
    }


def run(root: Path, valid: bool) -> None:
    data = np.concatenate([pairs(root, y) for y in range(2020, 2025)])
    coef = fit(data, False)
    extra = fit(data, True)
    LOG.info("Conditional moisture variance coefficients %s", np.round(coef[:, 1], 6))
    result = {
        "fit_years": [2020, 2021, 2022, 2023, 2024],
        "pairs": len(data),
        "coefficients": coef.tolist(),
    }
    for key, x in [("fit", data)] + ([("dev", pairs(root, 2025))] if valid else []):
        rows = []
        for mb in LEVELS[:5]:
            for low, high in ((2, 23), (24, 60)):
                a = x[(x[:, 1] == mb) & (x[:, 0] >= low) & (x[:, 0] <= high)]
                err = a[:, -1] - a[:, 3]
                row = {
                    "pressure": mb,
                    "leads": [low, high],
                    "n": len(a),
                    "observed": float((a[:, -1] >= 0.90).mean()),
                    "predicted": float((a[:, 3] >= 0.9).mean()),
                    "mean": float(err.mean()),
                    "sd": float(err.std()),
                    "rmse": float((err @ err / len(err)) ** 0.5),
                }
                rows.append(row)
                LOG.info(
                    "%s %d F%02d-%02d n=%d mean=%.3f sigma=%.3f wet observed %.3f predicted %.3f",
                    key,
                    mb,
                    low,
                    high,
                    len(a),
                    row["mean"],
                    row["sd"],
                    row["observed"],
                    row["predicted"],
                )
        result[key] = {
            "levels": rows,
            "mean": skill(x, coef),
            "spread": skill(x, extra),
        }
        LOG.info("%s comparison %s %s", key, result[key]["mean"], result[key]["spread"])
    (root / "moisture-uncertainty.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--valid", action="store_true")
    a = p.parse_args()
    run(a.root, a.valid)
