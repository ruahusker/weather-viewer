"""Calibrate rare station reports of freezing precipitation and ice pellets.

Report counts drop to a few hundred per cold season, with strong dependence
within storms. A regularized logistic model can use physically interpretable
predictors with far fewer degrees of freedom than the full precipitation head.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit

LOG = logging.getLogger(__name__)
CONTROL_WEIGHT = 20
WIDTH = 43
PENALTIES = (0.04, 0.16)


def design(x: np.ndarray) -> np.ndarray:
    """Fixed transformations of Environment.features, including temperatures aloft."""
    if x.ndim != 2 or x.shape[1] != 87:
        raise ValueError("Precipitation predictor layout changed")
    t, dew, pressure, cloud, vis, unc, water, amount, snow, ceiling, p6 = x[
        :, [0, 1, 6, 7, 8, 9, 10, 11, 12, 14, 17]
    ].T
    lead = x[:, 25]
    decay = 6 / (lead + 6)
    # A near-surface temperature and dew point combination, relative to freezing.
    moist = (0.72 * t + 0.28 * dew - 32) / 1.8
    a, b, have925, have850, positive = x[:, [55, 59, 79, 80, 81]].T
    low = np.where(have925 > 0, a, np.where(have850 > 0, b, x[:, 63]))
    high = np.where(have850 > 0, b, x[:, 63])
    warm = np.maximum(low, high)
    spread = unc / 1.8
    z = (t - 32) / 1.8 / (spread + 1)
    values = np.column_stack(
        (
            # Wet and snowy weather probabilities are in log odds, amount in log inches.
            np.minimum(water + 2, 2),
            np.maximum(water - 1, 0),
            np.minimum(snow + 3, 3),
            np.maximum(snow, 0),
            p6 / 2,
            amount + 2,
            (cloud - 75) / 30,
            (vis - 8) / 3,
            ceiling / 3,
            (t - dew) / 6,
            moist / 4,
            np.abs(moist + 2) / 5,
            np.maximum(moist, 0) / 3,
            z,
            np.maximum(z, 0),
            np.maximum(t - 32, 0) / (1.8 * (1 + spread)),
            np.abs(t - 30) / 7,
            np.maximum(26 - t, 0) / 6,
            # Include the warm layer as well as cases without melting aloft.
            np.clip(warm, -10, 8) / 4,
            np.minimum(warm, 0) / 5,
            positive / 3,
            np.maximum(0, high) / 4,
            (warm - moist) / 5,
            (low - high) / 6,
            np.where(have925 > 0, x[:, 56], x[:, 60]) / 4,
            x[:, 60] / 3,
            x[:, 64] / 5,
            # Nearby observed reports, topography, time horizon and winds.
            x[:, 28] * decay,
            x[:, 29] * decay,
            np.log1p(10 * x[:, 30]),
            x[:, 30] * decay,
            x[:, 27] / 600,
            decay - 0.5,
            (np.log1p(lead) - 2) / 1.5,
            (spread - 2) / 2,
            decay * (t - 32) / 8,
            decay * np.abs(t - 31) / 5,
            decay * np.maximum(warm, 0) / 6,
            expit(water) * decay,
            x[:, 2] / 8,
            x[:, 3] / 8,
            (x[:, 4] - 10) / 8,
            pressure / 15,
        )
    )
    return np.clip(values, -4, 4)


def coefficients(
    data: np.ndarray, y: np.ndarray, strength: float, control_weight: float = CONTROL_WEIGHT
) -> np.ndarray:
    """Minimize weighted log loss with damped Newton steps and an unpenalized intercept."""
    center = data.mean(0, dtype=np.float64)
    x = np.column_stack([np.ones_like(y), data - center])
    w = np.where(y > 0.5, 1.0, control_weight)
    coef = np.zeros(x.shape[1])
    coef[0] = np.log(y.sum() / (w.sum() - y.sum()))
    penalty = np.full(len(coef), strength * y.sum())
    penalty[0] = 0

    def objective(beta: np.ndarray) -> float:
        a = x @ beta
        return float(w @ (np.logaddexp(0, a) - a * y) + 0.5 * (penalty @ beta**2))

    for _ in range(18):
        p = expit(x @ coef)
        g = x.T @ (w * (p - y)) + penalty * coef
        h = x.T @ ((w * p * (1 - p))[:, None] * x)
        delta = np.linalg.solve(h + np.diag(penalty), g)
        before = objective(coef)
        for j in range(10):
            nxt = coef - (0.5**j) * delta
            if objective(nxt) < before:
                coef = nxt
                break
        else:
            break
        if np.max(np.abs(delta)) < 1e-4:
            break
    coef[0] -= coef[1:] @ center
    return coef.astype(np.float32)


def train(rows: np.ndarray) -> dict:
    """Keep every positive and sample controls uniformly, restoring their frequency in the fit."""
    rng = np.random.default_rng(712513)
    features, truth = [], []
    for start in range(0, len(rows), 120000):
        slab = rows[start : start + 120000]
        y = slab["y"][:, 5]
        take = np.isfinite(y) & ((rng.random(len(y)) < 1 / CONTROL_WEIGHT) | (y > 0))
        truth.append(y[take].astype(np.float32))
        features.append(design(slab["x"][take].astype(np.float32)))
    y = np.concatenate(truth)
    x = np.concatenate(features)
    if y.sum() < 400 or (y == 0).sum() < 10000:
        raise ValueError("Too few training reports for the freezing event")
    weights = [coefficients(x, y, r).tolist() for r in PENALTIES]
    LOG.info("Freezing reports: %d positives and %d weighted controls", y.sum(), (y == 0).sum())
    return {"events": int(y.sum()), "sample": len(y), "weights": weights}


def predict(x: np.ndarray, info: dict) -> np.ndarray:
    """Transition to the more conservative fit as present weather loses relevance."""
    weights = np.asarray(info["weights"], np.float32)
    if weights.shape != (2, WIDTH + 1) or not np.isfinite(weights).all():
        raise ValueError("Invalid freezing precipitation coefficients")
    near, far = (design(x) @ weights[:, 1:].T + weights[:, 0]).T
    fraction = np.clip((x[:, 25] - 3) / 3, 0, 1)
    return expit(near + fraction * (far - near))
