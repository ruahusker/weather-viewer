"""Fit and evaluate two conditional snowfall probabilities for six-hour windows."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .coverage import HORIZON
from .evaluation import reliability
from .interval_pairs import LEADS, load
from .interval_reports import IDS
from .release import digest
from .seasonal import skill, slot
from .snow_interval import NAMES, THRESHOLDS, SnowInterval, features

LOG = logging.getLogger(__name__)
BANDS = ((6, 12), (18, 24), (30, HORIZON))


def fit(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    """Regularized Bernoulli likelihood. Each verification has eight issue times."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if y.sum() < 200 or y.sum() == len(y):
        raise ValueError("Insufficient snow observations")

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = w[0] + x @ w[1:]
        r = (expit(z) - y) / len(LEADS)
        loss = np.sum(np.logaddexp(0, z) - z * y) / len(LEADS) + penalty * (w[1:] @ w[1:]) / 2
        return loss, np.r_[r.sum(), x.T @ r + penalty * w[1:]]

    initial = np.r_[logit(y.mean()), np.zeros(x.shape[1])]
    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-11}
    )
    if not result.success:
        raise RuntimeError(f"Interval probability fit did not converge: {result.message}")
    return result.x.astype(np.float32)


def events(rows: np.ndarray) -> np.ndarray:
    return rows["amount"][:, None] >= np.array(THRESHOLDS, np.float32)


def dates(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = rows["end"]
    return rows["site"], slot(t) // 8, (t + 3) % 24 // 6


def baseline(rows: np.ndarray) -> np.ndarray:
    """One count per observation. Pool sparse time bins toward the regional month."""
    observed = rows[rows["lead"] == LEADS[0]]
    shape = (len(IDS), 12, 4)
    counts = np.zeros(shape, np.float64)
    total = np.zeros(shape + (2,), np.float64)
    i = dates(observed)
    np.add.at(counts, i, 1)
    np.add.at(total, i, events(observed))
    month = (total.sum((0, 2)) + 0.5) / (counts.sum((0, 2))[:, None] + 2)
    local = (total.sum(2) + 96 * month) / (counts.sum(2)[..., None] + 96)
    sample = (total + 70 * local[:, :, None]) / (counts[..., None] + 70)
    return sample.astype(np.float32)


def matrix(rows: np.ndarray) -> np.ndarray:
    parts = []
    for i in range(0, len(rows), 32768):
        part = rows[i : i + 32768]
        parts.append(features(part["weather"].astype(np.float32), part["lead"]))
    return np.concatenate(parts)


def train(meta: dict, rows: np.ndarray, penalty: float = 8.0) -> SnowInterval:
    x = matrix(rows)
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = x.std(0, dtype=np.float64).clip(0.12).astype(np.float32)
    x = ((x - center) / scale).clip(-6, 6)
    wet, heavy = events(rows).T
    first = fit(x, wet, penalty)
    second = fit(x[wet], heavy[wet], penalty)
    return SnowInterval(
        center, scale, np.column_stack([first, second]), baseline(rows), {"train": meta, "penalty": penalty}
    )


def score(model: SnowInterval, rows: np.ndarray) -> dict:
    forecast = model.predict(matrix(rows))
    truth = events(rows).astype(np.float32)
    climate = model.rates[dates(rows)]
    result = {}
    if not np.isfinite(forecast).all():
        raise ValueError("Invalid six-hour probabilities")
    for h in LEADS:
        here = rows["lead"] == h
        exact = here & rows["exact"]
        block = {}
        for i, name in enumerate(NAMES):

            def compare(which: np.ndarray, col: int) -> dict:
                return skill(
                    rows["end"][which],
                    truth[which, col, None],
                    forecast[which, col, None],
                    climate[which, col, None],
                )

            metrics = compare(here, i)
            metrics["exact"] = compare(exact, i)
            metrics["forecast_rate"] = round(float(forecast[here, i].mean()), 6)
            metrics["observed_rate"] = round(float(truth[here, i].mean()), 6)
            metrics["reliability"] = reliability(forecast[here, i], truth[here, i])
            block[name] = metrics
        result[str(h)] = block
    return result


def approved(scores: dict, name: str) -> bool:
    """A wet bias cannot replace useful changes in the probability of snow."""
    for lo, hi in BANDS:
        selected = [r[name] for lead, r in scores.items() if lo <= int(lead) <= hi]
        n = sum(r["events"] for r in selected)
        expected = sum(r["forecast_rate"] * r["n"] for r in selected)
        gain = sum((r["reference"] - r["forecast"]) * r["n"] for r in selected)
        if gain <= 0 or n / len(selected) < 25 or not 0.5 * n <= expected <= 1.8 * n:
            return False
    return True


def run(source: Path, model: Path, selection: Path | None = None, test: Path | None = None) -> None:
    meta, rows = load(source)
    if selection:
        dev, sample = load(selection, True)
        if meta["end"] > dev["start"]:
            raise ValueError("Snow training and selection overlap")
        net = train(meta, rows)
        scores = score(net, sample)
        chosen = [name for name in NAMES if approved(scores, name)]
        net.info.update(selection=dev, products=chosen)
        model.parent.mkdir(exist_ok=True, parents=True)
        net.save(model)
        out = model.with_suffix(".json")
    else:
        net = SnowInterval.load(model)
        dev = net.info["selection"]
        if dev["end"] > meta["start"] or any(
            dev[k] != meta[k] for k in ("members", "calibration", "terrain", "softness", "projection")
        ):
            raise ValueError("Snow performance requires independent, matching forecasts")
        chosen = net.info["products"]
        scores = score(net, rows)
        sample = rows
        out = test
    result = {
        "first": (dev if selection else meta)["start"],
        "end": (dev if selection else meta)["end"],
        "selection": bool(selection),
        "model": digest(model),
        "products": chosen,
        "by_hour": scores,
        "sites": [IDS[i] for i in np.unique(sample["site"])],
        "method": "Six-hour SFQ readings within 10 minutes of valid time. Station-months require 90% coverage. "
        "Station/month/six-hour training frequencies shrink toward regional months. Exact matches also shown.",
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    LOG.info("Interval snow %s (%d stations)", chosen, len(result["sites"]))
    for k, v in scores.items():
        LOG.info(
            "F%s %s",
            k,
            [
                (a, r["events"], r["brier_skill"], r["forecast_rate"], r["observed_rate"])
                for a, r in v.items()
            ],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("model", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    run(**vars(ap.parse_args()))
