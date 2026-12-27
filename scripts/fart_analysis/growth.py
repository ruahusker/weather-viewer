"""Test selective filling of 20 dBZ gaps with FART-only weather.

One 3 km realization is the unchanged r29 forecast. A second realization
uses FART's echo-area probabilities in the precipitation prior, preserving
the network and noise. Treat it only as potential. Require support from
independently trained station reports before allowing additional echoes.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis import saturation
from scripts.fart_analysis.rain_fields import coarse
from scripts.fart_lifetime.render import check, ramp


def smooth(x: np.ndarray) -> np.ndarray:
    v = x.clip(0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def expand(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if v.ndim != 3 or v.shape[:2] != mask.shape or not np.isfinite(v).all():
        raise ValueError("Invalid forecast interpolation")
    geo = coarse(mask)
    u = cv2.remap(
        np.where(mask[..., None], v, 0.0).astype("f"),
        geo.x,
        geo.y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return u / geo.den[..., None]


def occupancy(x: np.ndarray) -> np.ndarray:
    # Smooth estimate of the area already occupied by moderate echoes.
    # No previous issue or observed image is available at forecast time.
    return cv2.GaussianBlur(
        ((x - 12.0) * 0.08).clip(0, 1), (31, 31), 6, borderType=cv2.BORDER_REPLICATE
    )


@dataclass
class Evidence:
    original: np.ndarray
    potential: np.ndarray
    mask: np.ndarray
    lead: int
    area: np.ndarray
    gauge: np.ndarray
    thunder: np.ndarray
    trend: np.ndarray
    water: np.ndarray
    humid: np.ndarray
    used: np.ndarray

    @classmethod
    def make(cls, d: dict, w: np.ndarray) -> Evidence:
        b = d["bands"].astype("f")
        stack = np.stack(
            [
                d["prob"][..., 1],
                b[1, ..., 1],
                d["surface"][..., 2],
                b[2, ..., 1] - b[0, ..., 1],
                w[..., 1],
                w[..., 3],
            ],
            -1,
        )
        p, g, t, trend, v, rh = np.moveaxis(expand(stack, d["coarse"]), -1, 0)
        x = d["base"]
        return cls(
            x,
            d["potential"],
            d["support"],
            int(d["lead"]),
            p,
            g,
            t,
            trend,
            v,
            rh,
            occupancy(x),
        )

    def opportunity(self, method: str) -> np.ndarray:
        if method == "ensemble":
            return self.area
        # The widespread, lower-thunder regime supports filling holes. A
        # higher storm chance alone says little about a specific 3 km cell.
        cap = 0.53 + 0.47 / (1.0 + (self.thunder / 0.026) ** 1.5)
        value = (0.45 * self.area + 0.55 * self.gauge) * cap
        if method == "columns":
            return (
                value
                + 0.025 * np.tanh(120 * self.water - 0.55)
                + 0.014 * np.tanh(14 * (self.humid - 0.115))
            )
        if method == "rain":
            return value
        raise ValueError("Unknown support")

    def gate(
        self, method: str, threshold: float, competition: float, trend: float
    ) -> np.ndarray:
        value = self.opportunity(method) + trend * np.tanh(8.0 * self.trend)
        demand = competition * smooth((self.used - 0.02) / 0.30)
        return smooth((value - threshold + 0.065 - demand) / 0.115)


@dataclass(frozen=True)
class Rule:
    method: str
    threshold: float
    competition: float = 0.0
    trend: float = 0.0
    fade: float = 0.0
    scale: float = 1.0

    def apply(self, e: Evidence) -> np.ndarray:
        gain = ramp(e.lead)
        if gain == 0:
            return e.original.copy()
        # Smoothly taper the high end toward the existing protected cores.
        x = e.original
        seed = np.maximum(e.potential, 0)
        seed = np.minimum(seed, 28.0) + 6.8 * np.tanh(
            np.maximum(seed - 28.0, 0.0) / 6.8
        )
        gate = e.gate(self.method, self.threshold, self.competition, self.trend)
        dry = smooth((e.thunder - 0.012) / 0.055) * smooth((0.20 - e.gauge) / 0.17)
        body = smooth((35.0 - x) / 10.0) * smooth(x / 12.0)
        old = np.maximum(x, 0) - body * self.fade * dry
        active = np.maximum(old, gate * seed * self.scale)
        y = np.maximum(x, 0) + gain * (active - np.maximum(x, 0))
        # No below-threshold background and no changes to existing cores.
        result = np.where(e.mask & (y >= gen.MIN_DBZ), y, gen.CLEAR_DBZ).astype("f")
        result[x >= 34.98] = x[x >= 34.98]
        check(x, result, e.mask)
        return result


def candidates() -> dict[str, Rule]:
    return {
        "echo": Rule("ensemble", 0.28),
        "station": Rule("rain", 0.175),
        "source": Rule("columns", 0.175),
        "unoccupied": Rule("rain", 0.13, 0.16),
        "supply": Rule("columns", 0.13, 0.16),
        "storm": Rule("rain", 0.125, 0.15, 0.04, 2.5),
        "balance": Rule("columns", 0.125, 0.15, 0.04, 2.5),
    }


def weather(data: dict, model: saturation.Moisture) -> list:
    water = model.diagnose(data["layers"], data["physics"])
    return [
        Evidence.make({k: v[i] for k, v in data.items()}, w)
        for i, w in enumerate(water)
    ]
