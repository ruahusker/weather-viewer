"""Predict the chance of measurable 24-hour precipitation and its median.

A sum of hourly means is an expected accumulation. A median answers a
different question when rain is unlikely. Fit ordered exceedances using
24 h reports rather than assuming that the hourly rain events are independent.
Only summary features that exist at the time of a FART issue enter the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

LEVELS = np.array(
    [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], "f"
)
LABELS = ("hour_sum", "hour_max", "total", "peak", "lead")
STATS = (
    "hit",
    "wet",
    "forecast",
    "false_dry",
    "n_dry",
    "brier",
    "mae",
    "mse",
    "water",
    "amount",
    "heavy_mae",
    "heavy_count",
)


def gather(p: np.ndarray, amount: np.ndarray, lead: int) -> np.ndarray:
    """Input probabilities and hourly means in inches for a single 24 h window."""
    if (
        p.shape[-1] != 24
        or p.shape != amount.shape
        or not np.isfinite(p + amount).all()
        or p.min() < 0.0
        or p.max() > 1.0
        or amount.min() < 0.0
        or amount.max() > 8.0
        or not 24 <= lead <= 60
    ):
        raise ValueError("Invalid 24-hour distribution input")
    return np.stack(
        [
            p.sum(-1),
            p.max(-1),
            amount.sum(-1),
            amount.max(-1),
            np.full(p.shape[:-1], lead, "f"),
        ],
        axis=-1,
    ).astype("f")


def features(stats: np.ndarray, mode: str) -> np.ndarray:
    if (
        stats.shape[-1] != len(LABELS)
        or not np.isfinite(stats).all()
        or stats.min() < 0.0
    ):
        raise ValueError("Missing accumulation input")
    total, peak, water, burst, lead = np.moveaxis(stats, -1, 0)
    if (
        np.any(peak > 1.0)
        or np.any(peak > total + 1e-5)
        or np.any(burst > water + 1e-5)
        or lead.min() < 24
        or lead.max() > 60
    ):
        raise ValueError("Window or probability error")
    hour = np.log1p(total * 3)
    a = np.log1p(water * 20)
    b = np.log1p(peak * 7.0)
    h = (lead - 42.0) / 18.0
    x = [hour, a, b, h]
    if mode == "duration":
        duration = total / (peak + 0.055)
        heavy = np.log1p(80.0 * burst)
        x.extend([duration * 0.15, heavy, b * h, a * h, hour * h, np.sqrt(water)])
    elif mode != "simple":
        raise ValueError("Unknown summary")
    return np.stack(x, axis=-1)


def median(p: np.ndarray) -> np.ndarray:
    """Use log interpolation to estimate the 50th percentile above 0.01 inches."""
    if (
        p.shape[-1] != len(LEVELS)
        or not np.isfinite(p).all()
        or p.max() > 1
        or p.min() < 0
        or np.any(np.diff(p, axis=-1) > 0)
    ):
        raise ValueError("Non-nested accumulation distribution")
    out = np.where(p[..., 0] >= 0.5, LEVELS[0], np.float32(0))
    for i in range(1, len(LEVELS)):
        f = (p[..., i - 1] - 0.5) / np.maximum(p[..., i - 1] - p[..., i], 1e-7)
        estimate = LEVELS[i - 1] * (LEVELS[i] / LEVELS[i - 1]) ** np.clip(f, 0.0, 1.0)
        out = np.where(
            p[..., i] >= 0.5, LEVELS[i], np.where(p[..., i - 1] >= 0.5, estimate, out)
        )
    return out


@dataclass
class Calibration:
    mode: str
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    strength: float

    def matrix(self, s: np.ndarray) -> np.ndarray:
        x = features(s, self.mode).astype(self.center.dtype)
        if (
            x.shape[-1] != len(self.center)
            or (self.scale <= 0).any()
            or not np.isfinite(self.center + self.scale).all()
        ):
            raise ValueError("Bad model scaling")
        norm = ((x - self.center) / self.scale).clip(-8.0, 8.0)
        return np.concatenate([np.ones_like(norm[..., :1]), norm], axis=-1)

    @classmethod
    def fit(
        cls,
        s: np.ndarray,
        observations: np.ndarray,
        times: np.ndarray,
        mode: str = "simple",
        strength: float = 0.00025,
    ) -> Calibration:
        date = times.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
        if (
            len(s) < 1000
            or s.ndim != 2
            or observations.shape != (len(s),)
            or times.shape != observations.shape
            or not np.all(date == 2025)
            or not np.isfinite(observations).all()
            or observations.min() < 0.0
            or not 0 < strength <= 0.01
        ):
            raise ValueError("Require valid 2025 reports")
        x = features(s, mode).astype(float)
        data = cls(
            mode,
            x.mean(0),
            x.std(0).clip(1.0e-6),
            np.zeros((x.shape[1] + 1, len(LEVELS))),
            strength,
        )
        design = data.matrix(s)
        penalty = np.eye(design.shape[1]) * len(s) * strength
        penalty[0, 0] = 1.0e-6
        for i, cut in enumerate(LEVELS):
            y = (observations >= cut - 1.0e-6).astype(float)
            w = data.weights[:, i]
            w[0] = np.log((y.sum() + 1) / (len(y) - y.sum() + 1))
            for _ in range(25):
                prob = expit(design @ w)
                gram = design.T @ (design * (prob * (1 - prob))[:, None]) + penalty
                step = np.linalg.solve(gram, design.T @ (y - prob) - penalty @ w)
                w += step / np.maximum(1.0, abs(step).max())
                if abs(step).max() < 1.0e-7:
                    break
            if not np.isfinite(w).all():
                raise ValueError("Fit diverged")
        return cls(
            mode,
            data.center.astype("f"),
            data.scale.astype("f"),
            data.weights.astype("f"),
            strength,
        )

    def predict(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keep the chance of a wet day within the Fréchet bounds of its hours."""
        shape = s.shape[:-1]
        if not np.isfinite(self.weights).all():
            raise ValueError("Bad fit values")
        raw = expit(
            self.matrix(s).reshape(-1, len(self.center) + 1) @ self.weights
        ).reshape(*shape, len(LEVELS))
        raw[..., 0] = np.clip(raw[..., 0], s[..., 1], np.minimum(1.0, s[..., 0]))
        p = np.minimum.accumulate(raw, axis=-1)
        return p, median(p)


def controls(s: np.ndarray, independent: np.ndarray) -> dict[str, np.ndarray]:
    count, peak, expected, _, _ = np.moveaxis(s, -1, 0)
    effective = 1.0 - (1.0 - peak) * np.exp(-0.25 * (count - peak))
    chance = np.clip(effective, peak, np.minimum(1.0, count))
    return {
        "peak": peak,
        "fixed": chance,
        "independent": independent,
        "mean-as-event": (expected >= 0.0095).astype("f"),
    }


def assess(y: np.ndarray, q: np.ndarray, a: np.ndarray) -> np.ndarray:
    if (
        q.shape != y.shape
        or a.shape != y.shape
        or not np.isfinite(y + q + a).all()
        or q.min() < 0
        or q.max() > 1
        or a.min() < 0
    ):
        raise ValueError("Bad 24-hour estimate")
    wet = y >= 0.009999
    dry = y < 0.00001
    issued = q >= 0.5
    heavy = y >= 1.0
    return np.stack(
        [
            wet & issued,
            wet,
            issued,
            issued & dry,
            dry,
            (q - wet) ** 2,
            abs(y - a),
            (y - a) ** 2,
            y,
            a,
            heavy * abs(y - a),
            heavy,
        ],
        axis=-1,
    )
