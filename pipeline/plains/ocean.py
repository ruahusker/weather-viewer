"""Bounded day-two temperature response to offshore pressure, wind and air mass changes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import buoys
from .coverage import HORIZON, NATIONAL, REGIONS
from .forecast import constrain

VERSION = 1
WIDTH = len(buoys.LAGS) * buoys.SITES * buoys.CHANNELS
LEADS = np.arange(30, HORIZON + 1, 6)
LIMIT = 1.25  # degrees F
SUBREGIONS = REGIONS if NATIONAL else ("KS", "NE", "MO", "IA")


def season(t: np.ndarray) -> np.ndarray:
    angle = t * (2 * np.pi / (365.2425 * 24))
    return np.column_stack((np.ones(len(t)), np.cos(angle), np.sin(angle)))


def spatial(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Smooth regional response with no jumps across state lines."""
    result = np.empty((len(points), len(centers)), np.float32)
    for first in range(0, len(points), 32768):
        rows = slice(first, first + 32768)
        distances = (points[rows, None, :2] - centers[None, :, :2]) / ([7, 5] if NATIONAL else [4, 3])
        weight = np.exp(-np.square(distances).sum(2))
        result[rows] = weight / weight.sum(1, keepdims=True)
    return result


def apply(fields: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """Preserve dew point and other relations when adjusting air temperature."""
    updated = fields.copy()
    updated[..., 0] += np.clip(correction, -LIMIT, LIMIT)
    return constrain(updated)


@dataclass
class Marine:
    normals: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    coefficients: np.ndarray
    info: dict

    @property
    def gain(self) -> float:
        return self.info["gain"]

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as output:
            np.savez(
                output,
                version=VERSION,
                signature=buoys.SIGNATURE,
                normals=self.normals,
                scale=self.scale,
                centers=self.centers,
                coefficients=self.coefficients,
                info=json.dumps(self.info, allow_nan=False),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Marine:
        shapes = {
            "normals": (buoys.SITES * buoys.CHANNELS, 3),
            "scale": (buoys.SITES * buoys.CHANNELS,),
            "centers": (len(SUBREGIONS), 2),
            "coefficients": (WIDTH, len(LEADS), len(SUBREGIONS)),
        }
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != VERSION or str(z["signature"]) != buoys.SIGNATURE:
                raise ValueError("Incompatible buoy response")
            inputs = {k: z[k] for k in shapes}
            for k, a in inputs.items():
                if not np.isfinite(a).all() or a.shape != shapes[k]:
                    raise ValueError("Invalid buoy parameters")
            result = cls(**inputs, info=json.loads(str(z["info"])))
            if (
                not 0 <= result.gain <= 1
                or (result.scale <= 0).any()
                or (np.abs(result.centers) > 180).any()
            ):
                raise ValueError("Invalid buoy response")
            return result

    def design(self, observed: np.ndarray, start: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """At issue t use only (t−4, t−1] and that same window 6, 12 and 24 hours earlier."""
        if times.min() - buoys.SPAN < start or times.max() > start + len(observed):
            raise ValueError("Buoy history does not span requested times")
        raw = observed.reshape(len(observed), -1)
        values = (raw - season(start + np.arange(len(raw))) @ self.normals.T) / self.scale
        values = values.reshape(observed.shape)
        data = []
        for lag in buoys.LAGS:
            rows = values[times[:, None] - lag - start - np.arange(1, 4)]
            coverage = np.isfinite(rows).sum(1)
            mean = np.nansum(rows, axis=1) / np.maximum(1, coverage)
            mean[coverage == 0] = np.nan
            if not lag:
                supported = np.isfinite(mean[..., 0])
                # Require pressure coverage across both bodies of water.
                complete = (
                    (supported[:, :6].sum(1) >= 2)
                    & (supported[:, 6:].sum(1) >= 5)
                    & (supported.sum(1) >= 9)
                )
                mean[~supported] = np.nan
                current = mean
                data.append(current)
            else:
                data.append(current - mean)
        x = np.stack(data, axis=-1).reshape(len(times), WIDTH)
        x[~complete] = 0
        return np.nan_to_num(x.clip(-4, 4)), complete

    def predict(self, x: np.ndarray, hours: np.ndarray) -> np.ndarray:
        """Interpolate the corrections between fixed forecast hours. Start neutral at hour 24."""
        knots = (x @ self.coefficients.reshape(WIDTH, -1)).reshape(len(x), len(LEADS), len(SUBREGIONS))
        h = ((np.asarray(hours) - 24) / 6).clip(0, len(LEADS))
        j = np.minimum(h.astype(int), len(LEADS) - 1)
        w = (h - j)[None, :, None]
        levels = np.concatenate((np.zeros_like(knots[:, :1]), knots), 1)
        return ((1 - w) * levels[:, j] + w * levels[:, j + 1]).clip(-LIMIT, LIMIT).astype(np.float32)

    def live(self, now: int, return_raw: bool = False):
        observed, sites = buoys.recent(now)
        design, ok = self.design(observed, now - buoys.SPAN, np.array([now]))
        pred = None if not ok[0] else self.gain * self.predict(design, np.arange(HORIZON + 1))[0]
        if return_raw:
            return pred, sites, observed
        return pred, sites
