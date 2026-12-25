"""Six-hour new-snow chances conditional on our own forecast trajectories.

The probability of half an inch is the chance of measurable snowfall times
the conditional chance of reaching half an inch. This enforces nesting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from .coverage import HORIZON
from .interval_reports import IDS
from .products import SNOW_6H

NAMES = SNOW_6H
THRESHOLDS = (0.1, 0.5)
VERSION = 1


def features(x: np.ndarray, lead: np.ndarray | int) -> np.ndarray:
    """Six hourly states, ending at lead. Use soft phase features even at 32 F."""
    if x.ndim != 3 or x.shape[1:] != (6, 18):
        raise ValueError("Expected six consecutive hourly states")
    h = np.broadcast_to(np.asarray(lead, np.float32), (len(x),))
    if not np.all((h >= 6) & (h <= HORIZON)):
        raise ValueError("Unfinished snow window")
    liquid, pop, snow, thunder, t, d, warm, middle, spread, wind, pressure, cover, cold = x[
        :, :, :13
    ].transpose(2, 0, 1)
    total = liquid.sum(1)
    six = snow.sum(1)
    peak = snow.max(1)
    weight = (snow + 0.01) / (six + 0.06)[:, None]
    parts = [
        np.log(0.003 + six),
        np.log(0.004 + peak),
        np.log1p(80 * six),
        np.log(0.003 + total),
        np.log1p(40 * total),
        np.log1p(70 * liquid.max(1)),
        np.log(0.003 + cold.sum(1)),
        np.log1p(50 * cold.sum(1)),
        np.log(0.003 + pop.sum(1)),
        np.log1p(8 * pop.sum(1)),
        np.log(0.005 + six / (0.02 + pop.sum(1))),
        (weight * t).sum(1).clip(5, 47),
        (weight * d).sum(1).clip(0, 46),
        (weight * (t - 32).clip(-6, 6)).sum(1),
        (weight * warm).sum(1).clip(-12, 10),
        (weight * middle).sum(1).clip(-30, 5),
        np.log1p(100 * thunder.sum(1)),
        np.log1p(spread.mean(1)),
        wind.mean(1),
        pressure.mean(1),
        cover.mean(1),
        h / 24,
        np.sqrt(h / 24),
        np.log(0.01 + six) * np.sqrt(h / 24),
        (weight * np.maximum(t - 33, 0)).sum(1).clip(0, 18),
    ]
    return np.column_stack(parts).astype(np.float32)


@dataclass
class SnowInterval:
    center: np.ndarray
    scale: np.ndarray
    coeff: np.ndarray
    rates: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(
                f,
                version=VERSION,
                center=self.center,
                scale=self.scale,
                coeff=self.coeff,
                rates=self.rates,
                info=json.dumps(self.info, allow_nan=False),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> SnowInterval:
        with np.load(path, allow_pickle=False) as f:
            if int(f["version"]) != VERSION:
                raise ValueError("Unexpected six-hour snowfall version")
            obj = cls(f["center"], f["scale"], f["coeff"], f["rates"], json.loads(str(f["info"])))
        n = features(np.zeros((1, 6, 18), dtype=np.float32), 6).shape[1]
        if (
            obj.coeff.shape != (n + 1, 2)
            or obj.center.shape != (n,)
            or obj.scale.shape != (n,)
            or obj.rates.shape != (len(IDS), 12, 4, 2)
            or np.any(obj.scale <= 0)
            or not np.all((obj.rates >= 0) & (obj.rates <= 1))
            or not all(np.isfinite(v).all() for v in (obj.center, obj.scale, obj.coeff))
            or [k for k in NAMES if k in obj.info["products"]] != obj.info["products"]
        ):
            raise ValueError("Invalid six-hour snowfall parameters")
        return obj

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        result = expit(((matrix - self.center) / self.scale).clip(-6, 6) @ self.coeff[1:] + self.coeff[0])
        result[:, 1] *= result[:, 0]
        return result

    def fields(self, history: list[np.ndarray], lead: int) -> dict[str, np.ndarray]:
        if not self.info["products"] or lead < 6:
            return {}
        if len(history) < 6:
            raise ValueError("Expected six complete forecast hours")
        output = np.empty((len(history[-1]), 2), np.float32)
        for i in range(0, len(output), 8192):
            part = slice(i, i + 8192)
            x = np.stack([row[part] for row in history[-6:]], axis=1)
            output[part] = self.predict(features(x, lead))
        if not np.isfinite(output).all():
            raise ValueError("Invalid interval snow probabilities")
        return {k: output[:, j] * 100 for j, k in enumerate(NAMES) if k in self.info["products"]}
