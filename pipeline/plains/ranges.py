"""Asymmetric central 80% ranges around our surface forecasts.

The small network predicts six positive distances from the point forecasts.
It runs in NumPy on the publisher and can be trained on a second machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coverage import HORIZON

VERSION = 1
FIELDS = ("temp_2m", "dewpoint_2m", "wind_speed")
COLUMNS = (0, 1, 4)
P90 = 1.2815515655
SHAPES = ((58, 48), (48,), (48, 32), (32,), (32, 6), (6,))
SAMPLES = np.dtype(
    [
        ("valid", "<i4"),
        ("lead", "u1"),
        ("site", "<i2"),
        ("where", "<f4", 3),
        ("base", "<f2", 18),
        ("early", "<f2", 9),
        ("truth", "<f2", 3),
    ]
)


def features(
    valid: np.ndarray, lead: np.ndarray, points: np.ndarray, early: np.ndarray, base: np.ndarray
) -> np.ndarray:
    """Only use the initial state and the original forecast for this lead."""
    a = np.asarray(base, dtype=np.float32)
    initial = np.asarray(early[:, :9], dtype=np.float32)
    lead = np.asarray(lead, dtype=np.float32)
    phase = (valid % 24 - 18) * np.pi / 12
    hour = ((valid - lead) % 24 - 18) * np.pi / 12
    year = valid * (2 * np.pi / (365.2425 * 24))
    return np.column_stack(
        (
            points,
            lead,
            np.log1p(lead),
            np.cos(phase),
            np.sin(phase),
            np.cos(hour),
            np.sin(hour),
            np.cos(year),
            np.sin(year),
            initial,
            a,
            np.log(a[:, 9].clip(0.3)),
            np.sqrt(a[:, 10:].clip(0)),
            a[:, 0] - a[:, 1],
            a[:, 5] - a[:, 4],
            (a[:, :9] - initial) / np.sqrt(lead[:, None]),
        )
    ).astype(np.float32)


def scale(base: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Normalize learning targets. Only T has a pre-existing calibrated interval."""
    v = base[:, 9].astype(np.float32)
    return np.column_stack((P90 * v, 1.5 * v, 2 + np.log1p(lead.astype(np.float32)))).clip(0.5, 25)


def layers(net: list[np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c, d, e, f = net
    h = np.tanh(x @ a + b)
    q = np.tanh(h @ c + d)
    z = np.tanh(q @ e + f)
    return z, h, q


def limits(weather: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Quantiles of dew point cannot exceed the matching T quantiles. Clip calm winds."""
    center = weather[..., COLUMNS].astype(np.float32)
    low = center - distances[..., 0, :]
    high = center + distances[..., 1, :]
    low[..., 2] = np.maximum(low[..., 2], 0)
    for bound in (low, high):
        bound[..., 1] = np.minimum(bound[..., 0], bound[..., 1])
    return np.stack([low, high], axis=-2)


@dataclass
class Ranges:
    center: np.ndarray
    scale: np.ndarray
    net: list[np.ndarray]
    gain: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".partial")
        path.parent.mkdir(exist_ok=True, parents=True)
        with tmp.open("wb") as f:
            np.savez(
                f,
                version=VERSION,
                center=self.center,
                scale=self.scale,
                gain=self.gain,
                info=json.dumps(self.info, allow_nan=False),
                **{f"w{i}": a for i, a in enumerate(self.net)},
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Ranges:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != VERSION:
                raise ValueError("Unsupported prediction interval format")
            model = cls(
                data["center"],
                data["scale"],
                [data[f"w{i}"] for i in range(len(SHAPES))],
                data["gain"],
                json.loads(str(data["info"])),
            )
        arrays = [model.center, model.scale, model.gain, *model.net]
        for v, expected in zip(arrays, ((58,), (58,), (3,), *SHAPES), strict=True):
            if v.shape != expected or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError("Bad prediction interval weights")
        if np.any(model.scale <= 0) or np.any((model.gain < 0) | (model.gain > 1)):
            raise ValueError("Invalid prediction interval normalization")
        if model.products() != model.info["products"]:
            raise ValueError("Prediction interval product mismatch")
        return model

    def products(self) -> list[str]:
        return [
            f"{name}_p{q}"
            for name, weight in zip(FIELDS, self.gain, strict=True)
            if weight
            for q in (10, 90)
        ]

    def predict(
        self, valid: np.ndarray, lead: np.ndarray, points: np.ndarray, early: np.ndarray, base: np.ndarray
    ) -> np.ndarray:
        """Return distances below and above the forecast, with a bounded working set."""
        result = np.empty((len(base), 2, 3), np.float32)
        for i in range(0, len(base), 16384):
            s = slice(i, i + 16384)
            x = features(valid[s], lead[s], points[s], early[s], base[s])
            z, _, _ = layers(self.net, ((x - self.center) / self.scale).clip(-5, 5))
            distances = scale(base[s], lead[s])[:, None, :] * np.exp(1.1 * z).reshape(-1, 2, 3)
            # Keep the previous temperature range when the selected blend is zero.
            baseline = P90 * base[s, 9].astype(np.float32)[:, None]
            distances[:, :, 0] = baseline + self.gain[0] * (distances[:, :, 0] - baseline)
            result[s] = distances
        return result

    def fields(
        self,
        valid: int,
        lead: int,
        points: np.ndarray,
        early: np.ndarray,
        base: np.ndarray,
        weather: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if not 1 <= lead <= HORIZON:
            raise ValueError("Ranges require a forecast lead")
        d = self.predict(np.full(len(base), valid), np.full(len(base), lead), points, early, base)
        bounds = limits(weather, d)
        return {
            f"{name}_p{quantile}": bounds[:, q, j]
            for j, name in enumerate(FIELDS)
            if self.gain[j]
            for q, quantile in enumerate((10, 90))
        }


def interval_score(low: np.ndarray, high: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Proper central 80% interval score, expressed in the field's physical units."""
    return high - low + 10.0 * (np.maximum(low - truth, 0) + np.maximum(truth - high, 0))


def report(
    low: np.ndarray,
    high: np.ndarray,
    truth: np.ndarray,
    reference: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Assess both tail errors and width so wider ranges cannot win by coverage alone."""
    ok = np.isfinite(low) & np.isfinite(high) & np.isfinite(truth)
    if reference:
        ok &= np.isfinite(reference[0]) & np.isfinite(reference[1])
    if not ok.any():
        return {"n": 0}
    lo, hi, y = low[ok], high[ok], truth[ok]
    if np.any(lo > hi):
        raise ValueError("Crossed prediction interval")
    score = float(interval_score(lo, hi, y).mean(dtype=np.float64))
    metrics = {
        "n": len(y),
        "coverage": round(float(((lo <= y) & (hi >= y)).mean()), 5),
        "below": round(float((lo > y).mean()), 5),
        "above": round(float((hi < y).mean()), 5),
        "width": round(float((hi - lo).mean(dtype=np.float64)), 5),
        "score": round(score, 5),
    }
    if reference:
        r = interval_score(reference[0][ok], reference[1][ok], y).mean(dtype=np.float64)
        if r > 0:
            metrics.update(reference_score=round(float(r), 5), skill=round(float(1 - score / r), 5))
    return metrics
