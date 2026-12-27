"""Time-varying reliance on transport, trained only in 2023 and 2024.

The corrections all have zero intercept. Pool neighboring flight times and
regularize most strongly when the transported signal nearly disappears.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import lsq_linear

from scripts.fart_analysis.background import NLEVEL
from scripts.fart_analysis.calendar import digest

if TYPE_CHECKING:
    from scripts.fart_analysis.air_score import Cases

FIT = (2023, 2024)
KNOTS = np.array([2, 6, 10, 18, 30, 42, 54])


def solve(
    x: np.ndarray,
    y: np.ndarray,
    kernel: np.ndarray,
    prior: np.ndarray,
    penalty: np.ndarray,
    upper: np.ndarray,
    robust: float,
) -> np.ndarray:
    """Bounded, robust local least squares with a physical shrinkage target."""
    ok = (kernel > 1.0e-4) & np.isfinite(y)
    b = y[ok].astype(float)
    a = x[ok].astype(float)
    w = kernel[ok].astype(float)
    if w.sum() < 200 or not np.isfinite(a).all():
        raise ValueError("Insufficient training measurements")
    mult = w
    reg = penalty * w.sum()
    for _ in range(4):
        xt = a.T * mult
        # Factor the small normal matrix. Bounding the Cholesky solve is
        # equivalent to bounding the full weighted regression.
        lhs = xt @ a + np.diag(reg)
        rhs = xt @ b + reg * prior
        chol = np.linalg.cholesky(lhs)
        beta = lsq_linear(chol.T, np.linalg.solve(chol, rhs), bounds=(0.0, upper))
        if not beta.success:
            raise ValueError("Weight fit failed")
        mult = w * np.minimum(1.0, robust / np.maximum(abs(b - a @ beta.x), 1.0e-6))
    return beta.x


def fit(training: list[Cases]) -> np.ndarray:
    years = tuple(
        int(c.time[0].astype("datetime64[h]").astype("datetime64[Y]").astype(int))
        + 1970
        for c in training
    )
    if years != FIT:
        raise ValueError("Only 2023 and 2024 may inform the gain")
    from scripts.fart_analysis.calendar import issues

    for y, c in zip(years, training, strict=True):
        if not np.array_equal(c.time, issues(y)):
            raise ValueError("Unknown gain schedule")
    x = np.concatenate([c.increments for c in training])
    y = np.concatenate([c.observed - c.original for c in training])
    h = np.concatenate([c.h for c in training])
    knots = np.zeros((len(KNOTS), NLEVEL, 3))
    for i, t in enumerate(KNOTS):
        time = np.exp(-0.5 * ((h - t) / (3.0 + 0.2 * t)) ** 2)
        w = np.broadcast_to(time[..., None], x.shape[:3])
        for j in range(NLEVEL):
            # Fit passive vapor and the additional contribution from moving
            # along the measured wind corrections. The latter can vanish.
            u = x[..., j, 0]
            z = x[..., j, 1] - u
            p = solve(
                np.stack((u, z), -1),
                y[..., j, 0],
                w,
                np.array([0.8, 0.08]),
                np.array([1.2, 1.7]),
                np.array([1.55, 0.7]),
                22.0,
            )
            vector = x[..., j, 3:5, None]
            speed = solve(
                vector,
                y[..., j, 1:],
                np.broadcast_to(w[..., None], vector.shape[:-1]),
                np.array([0.95]),
                np.array([0.035]),
                np.array([1.6]),
                6.0,
            )
            knots[i, j] = (p[0], min(p[0], p[1]), speed[0])
    weights = np.stack(
        [np.interp(np.arange(61), KNOTS, b) for b in knots.reshape(len(knots), -1).T], 1
    )
    return weights.reshape(61, NLEVEL, 3).astype("f")


@dataclass
class Gain:
    table: np.ndarray

    def __post_init__(self) -> None:
        v = self.table
        if (
            v.shape != (61, NLEVEL, 3)
            or not np.isfinite(v).all()
            or (v < 0).any()
            or (v > [1.551, 0.701, 1.601]).any()
            or (v[..., 1] > v[..., 0]).any()
        ):
            raise ValueError("Suspicious gain")

    @classmethod
    def read(cls, path: Path, sha: str) -> Gain:
        if digest(path) != sha:
            raise ValueError("Changed calibration")
        return cls(np.load(path, allow_pickle=False))

    def values(
        self, fields: np.ndarray, h: np.ndarray | int, method: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if method not in ("joint", "geometry", "independent"):
            raise ValueError("Unknown trajectory")
        if fields.shape[-2:] != (NLEVEL, 6) or np.min(h) < 0 or np.max(h) > 60:
            raise ValueError("Unexpected transport shapes")
        weights = np.expand_dims(self.table[h], axis=-3)
        passive = fields[..., 5 if method == "geometry" else 0]
        coupled = fields[..., 2 if method == "geometry" else 1]
        wet = passive * weights[..., 0]
        if method != "independent":
            wet += weights[..., 1] * (coupled - passive)
        uv = weights[..., 2, None] * fields[..., 3:5]
        uv *= np.minimum(1.0, 6.0 / np.maximum(0.001, np.linalg.norm(uv, axis=-1)))[
            ..., None
        ]
        return wet.clip(-22.0, 22.0), uv

    def predict(self, c: Cases, method: str) -> np.ndarray:
        return c.apply(*self.values(c.increments, c.h, method))
