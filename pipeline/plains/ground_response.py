"""Estimate bounded temperature and dew-point effects of observed ground conditions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ground
from .coverage import HORIZON, NATIONAL
from .forecast import constrain

GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48)) + (((49, 60),) if NATIONAL else ())
NAMES = ("snow_cover", "antecedent_rain")
SIZE = (4, 6)
CAP = (3.5, 2.0)
WEATHER = 12


def project(points: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Near-site and regional structure, attenuated where observations are scarce."""
    raw = raw[..., :5]
    narrow, nc = ground.average(ground.kernel(points, 32.0, 24), raw, 1.25)
    broad, bc = ground.average(ground.kernel(points, 93.0, 72), raw, 4.0)
    narrow[..., 2:] = np.log1p(narrow[..., 2:] * [5, 9, 10])
    broad[..., 2:] = np.log1p(broad[..., 2:] * [5, 9, 10])
    broad[..., 2:] -= [0.18, 0.50, 0.57]
    narrow[..., 2:] -= [0.18, 0.50, 0.57]
    local = (narrow - broad) * nc * bc
    region = broad * bc
    return tuple(np.concatenate((region[..., s], local[..., s]), -1) for s in (slice(2), slice(2, 5)))


def weather(fields: np.ndarray, initial: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Weather interactions shared by both types of surface measurements."""
    temp = fields[..., 0]
    day = (valid % 24 - 18) * (np.pi / 12)
    sun = np.broadcast_to(np.cos(day)[..., None], temp.shape)
    hour = np.broadcast_to(np.sin(day)[..., None], temp.shape)
    return (
        np.stack(
            (
                np.ones_like(temp),
                sun,
                hour,
                (fields[..., 7] - 50) / 50,
                (fields[..., 4] - 10) / 10,
                (temp - initial[..., 0]) / 15,
                (fields[..., 6] - initial[..., 6]) / 10,
                (temp - fields[..., 1]) / 16,
                (temp - 40) / 35,
                np.clip((temp - 32) / 10, -1, 1),
                np.clip((initial[..., 0] - 32) / 10, -1, 1),
                np.maximum(sun, 0) * (1 - fields[..., 7] / 100),
            ),
            -1,
        )
        .clip(-2.5, 2.5)
        .astype(np.float32)
    )


def design(land: np.ndarray, met: np.ndarray) -> np.ndarray:
    return (land[..., None] * met[..., None, :]).reshape(*met.shape[:-1], -1)


@dataclass
class Response:
    coef: tuple[np.ndarray, ...]
    gain: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                signature=ground.inventory()[2],
                version=ground.VERSION,
                snow=self.coef[0],
                rain=self.coef[1],
                gain=self.gain,
                info=json.dumps(self.info),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Response:
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != ground.VERSION or str(z["signature"]) != ground.inventory()[2]:
                raise ValueError("Different ground observation inventory")
            coef = z["snow"], z["rain"]
            for size, values in zip(SIZE, coef):
                if values.shape != (HORIZON + 1, size * WEATHER, 2) or not np.isfinite(values).all():
                    raise ValueError("Invalid ground response")
            gain = z["gain"]
            if gain.shape != (HORIZON + 1, 2, 2) or not np.all((gain >= 0) & (gain <= 1)) or gain[0].any():
                raise ValueError("Invalid adjustment gain")
            return cls(coef, gain, json.loads(str(z["info"])))

    def shift(self, k: int, lead: int, x: np.ndarray) -> np.ndarray:
        return (x @ self.coef[k][lead]).clip(-CAP[k], CAP[k])

    def apply(
        self, now: int, lead: int, f: np.ndarray, init: np.ndarray, land: tuple[np.ndarray, ...]
    ) -> np.ndarray:
        if lead == 0 or not self.gain[lead].any():
            return f
        met = weather(f, init, np.asarray(now + lead))
        updated = f.copy()
        for k in range(2):
            if self.gain[lead, k].any():
                x = design(land[k], met)
                updated[..., :2] += self.gain[lead, k] * self.shift(k, lead, x)
        return constrain(updated)
