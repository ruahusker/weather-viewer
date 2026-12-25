"""A discrete distribution of the strongest ASOS wind within each forecast hour."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from torch import Tensor, nn

from .observations import KT_MPH
from .products import GUSTS
from .training import site_signature

VERSION = 1
PRODUCTS = GUSTS
THRESHOLDS = (40, 50)
BINS = 71  # Whole knots. Pool exceptionally sparse 70 kt and stronger reports.
CUTOFFS = tuple(int(np.ceil(x / KT_MPH)) for x in THRESHOLDS)
IDENTITY = np.array([[0, 1], [0, 1]], np.float32)


class GustNet(nn.Module):
    """Predict corrections to a broad prior based on the forecast wind and lead time."""

    def __init__(self, inputs: int, hidden: int = 64) -> None:
        super().__init__()
        self.hidden = hidden
        self.register_buffer("center", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.register_buffer("bins", torch.arange(BINS, dtype=torch.float32), persistent=False)
        self.shape = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, BINS),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Same fields as the hydro network. Speed and report-time gust in mph,
        # lead in hours. A heavy-tailed prior allows for unexpected convective gusts.
        center = (1.02 * x[:, 4] + 0.41 * x[:, 5] + 1.8) / KT_MPH
        width = 1.5 + 0.061 * center + 0.75 * torch.sqrt(x[:, 25].clamp_min(1))
        r = (self.bins - center[:, None]) / width[:, None]
        return self.shape(((x - self.center) / self.scale).clamp(-6, 6)) - 2.5 * torch.log1p(
            0.25 * r.square()
        )


def fields(probability: np.ndarray) -> np.ndarray:
    """Quantiles interpolate within the one-knot measurement bins. Thresholds use whole knots."""
    cumulative = probability.cumsum(1)
    rows = np.arange(len(probability))
    result = []
    for p in (0.5, 0.9):
        k = (cumulative < p).sum(axis=1).clip(max=BINS - 1)
        position = 1 - (cumulative[rows, k] - p) / probability[rows, k].clip(1e-8)
        gust = (k - 0.5 + position.clip(0, 1)).clip(0, BINS - 1) * KT_MPH
        result.append(gust)
    for k in CUTOFFS:
        result.append(probability[:, k:].sum(1).clip(0, 1))
    return np.column_stack(result).astype(np.float32)


def calibrated(p: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Recalibrate P(40) and P(50 given 40) without moving a zero or certain event."""
    q = expit(coefficients[:, 0] + coefficients[:, 1] * logit(p.clip(1e-8, 1 - 1e-7)))
    return np.where((p <= 0) | (p >= 1), p, q)


def redistribute(pdf: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Adjust three mass intervals as a unit so thresholds and quantiles agree."""
    a, b = CUTOFFS
    mass = np.stack([pdf[:, :a].sum(1), pdf[:, a:b].sum(1), pdf[:, b:].sum(1)], axis=1)
    p = mass[:, 1] + mass[:, 2]
    rates = np.column_stack([p, mass[:, 2] / p.clip(1e-20)]).clip(0, 1)
    first, second = calibrated(rates, coefficients).T
    target = np.column_stack([1 - first, first * (1 - second), first * second])
    factors = np.divide(target, mass, out=np.zeros_like(mass), where=mass > 0)
    updated = pdf.copy()
    for i, sl in enumerate((slice(None, a), slice(a, b), slice(b, None))):
        updated[:, sl] *= factors[:, i, None]
    return updated / updated.sum(1, keepdims=True).clip(1e-20)


@dataclass
class GustModel:
    network: GustNet
    info: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "info": self.info,
                "state": self.network.state_dict(),
                "hidden": self.network.hidden,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> GustModel:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["version"] != VERSION or state["inventory"] != site_signature():
            raise ValueError("Incompatible gust model or station order")
        model = GustNet(len(state["state"]["center"]), state["hidden"])
        model.load_state_dict(state["state"])
        if not set(state["info"]["products"]) <= set(PRODUCTS):
            raise ValueError("Invalid gust products")
        if "tails" in state["info"]:
            co = np.asarray(state["info"]["tails"])
            if (
                co.shape != (2, 2)
                or not np.all(np.abs(co[:, 0]) <= 1.5)
                or not np.all((co[:, 1] >= 0.7) & (co[:, 1] <= 1.3))
            ):
                raise ValueError("Invalid gust calibration")
        return cls(model.eval(), state["info"])

    @torch.inference_mode()
    def predict(self, x: np.ndarray) -> np.ndarray:
        result = np.empty((len(x), len(PRODUCTS)), np.float32)
        co = np.asarray(self.info.get("tails", IDENTITY), dtype=np.float32)
        adjust = not np.array_equal(co, IDENTITY)
        for i in range(0, len(x), 8192):
            block = slice(i, i + 8192)
            scores = self.network(torch.from_numpy(x[block].astype(np.float32, copy=False)))
            density = scores.softmax(1).numpy()
            result[block] = fields(redistribute(density, co) if adjust else density)
        if not np.isfinite(result).all():
            raise ValueError("Invalid forecast for hourly maximum wind")
        return result

    def maps(self, x: np.ndarray) -> dict[str, np.ndarray]:
        values = self.predict(x)
        values[:, 2:] *= 100
        return {key: values[:, i] for i, key in enumerate(PRODUCTS) if key in self.info["products"]}
