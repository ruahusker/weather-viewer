"""Matched, regularized binomial regressions to check nonlinear over-fitting.

Training reads only independently sampled 2020–24 radar cells. The small
ridge penalty is measured per 15 km cell, matched across all predictors and
arms. Probabilities have the same monotonic constraints as the neural nets.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.special import expit

from pipeline.plains.moisture_echo import (
    ADIABATIC,
    AREA_MODES,
    MODES,
    WITH_HISTORY,
    Calibration,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.learn import Matrix, evaluate, load

LOG = logging.getLogger(__name__)


def regress(
    x: np.ndarray, y: np.ndarray, area: np.ndarray, penalty: float, steps: int = 30
) -> np.ndarray:
    """Newton's method with backtracking and an unpenalized intercept."""
    if (
        x.ndim != 2
        or x.shape[0] != len(y)
        or y.shape != area.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(area).all()
        or np.any((y < 0) | (y > 1))
        or np.any(area <= 0)
        or not 0 < penalty <= 1.0
    ):
        raise ValueError("Invalid binomial fit")
    w = area.astype(float) / area.sum(dtype=float)
    y = y.astype(float)
    target = np.clip(np.dot(w, y), 1e-6, 1.0 - 1e-6)
    weights = np.zeros(x.shape[1] + 1)
    weights[0] = np.log(target / (1.0 - target))
    l2 = np.full_like(weights, penalty)
    l2[0] = 0.0

    def cost(theta: np.ndarray, eta: np.ndarray) -> float:
        return float(w @ (np.logaddexp(eta, 0) - y * eta) + 0.5 * l2 @ theta**2)

    eta = np.full(len(x), weights[0])
    score = cost(weights, eta)
    for _ in range(steps):
        p = expit(eta)
        r = w * (p - y)
        grad = np.r_[r.sum(), x.T @ r] + l2 * weights
        if np.abs(grad).max() < 2.0e-8:
            return weights
        w2 = w * p * (1.0 - p)
        first = x.T @ w2
        hess = np.diag(l2)
        hess[0, 0] = w2.sum()
        hess[0, 1:] = first
        hess[1:, 0] = first
        hess[1:, 1:] += x.T @ (x * w2[:, None])
        delta = np.linalg.solve(hess, grad)
        scale = 1.0
        dx = delta[0] + x @ delta[1:]
        for _ in range(32):
            test = weights - scale * delta
            tmp = eta - scale * dx
            after = cost(test, tmp)
            if after <= score - 1.0e-4 * scale * (grad @ delta):
                weights, eta, score = test, tmp, after
                break
            scale *= 0.5
        else:
            raise ArithmeticError("Binomial fit stalled")
    raise ArithmeticError("Binomial fit did not converge")


def linear_member(coefficients: np.ndarray) -> list[np.ndarray]:
    """Use SiLU(z) - SiLU(-z) = z to share the same inference code exactly."""
    if coefficients.ndim != 2 or coefficients.shape[1] != 8:
        raise ValueError("Expected four thresholds and two probability outcomes")
    sign = np.vstack((np.eye(8, dtype="f"), -np.eye(8, dtype="f")))
    half = coefficients.astype("f")
    zero = np.zeros(16, dtype="f")
    return [half[1:] @ sign.T, zero, sign @ sign.T, zero, sign, half[0]]


def fit(d: Matrix, mode: str, penalty: float, training: np.ndarray) -> Calibration:
    data = d.features(mode, training)
    mu = data.mean(0, dtype=float).astype("f")
    scale = (1 / np.maximum(data.std(0, dtype=float), 0.01)).astype("f")
    use = np.flatnonzero(np.ptp(data, axis=0) > 1.0e-7)
    x = np.ascontiguousarray(
        ((data[:, use] - mu[use]) * scale[use]).clip(-6, 6), dtype=float
    )
    coeff = np.zeros((len(mu) + 1, 8))
    for j in range(8):
        coeff[np.r_[0, use + 1], j] = regress(
            x, d.y[training, j], d.area[training], penalty
        )
        LOG.info("%s level %d with %d predictors", mode, j, len(use))
    cal = Calibration(mode, mu, scale, [linear_member(coeff)])
    return cal


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", nargs="+", choices=MODES, required=True)
    p.add_argument("--sample", type=int, default=32)
    p.add_argument("--penalty", type=float, default=0.002)
    p.add_argument("--early", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    d = load(
        a.root,
        "train",
        a.sample,
        lifting=bool(set(a.mode) & set(WITH_HISTORY)),
        area=bool(set(a.mode) & set(AREA_MODES)),
        thermal=bool(set(a.mode) & set(ADIABATIC)),
    )
    train = d.year <= (2023 if a.early else 2024)
    for mode in a.mode:
        dest = a.out / f"{mode}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        cal = fit(d, mode, a.penalty, train)
        report = {
            "mode": mode,
            "fit": d.report,
            "algorithm": "binomial",
            "penalty": a.penalty,
            "last_year": int(d.year[train].max()),
        }
        if a.early:
            report["held_out"] = evaluate(cal, d, ~train)
        cal.save(dest)
        report["sha256"] = sha(dest)
        dest.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        assert Calibration.load(dest, mode).mode == mode


if __name__ == "__main__":
    main()
