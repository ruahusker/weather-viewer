"""Quantiles of neighborhood base reflectivity from observed radar sweeps.

Resolve the three disjoint groups below 20, 20–34 and at least 35 dBZ.
The trained group frequencies are the released echo guidance, including
valid short-term radar adjustments. A second network resolves the intensity
within each group. The combined distribution remains normalized.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .fusion import features
from .products import STRENGTH
from .training import site_signature

VERSION = 1
PRODUCTS = STRENGTH
# Bin zero is no measurable echo at the 5 dBZ plotting threshold.
# Remaining bins have lower edges 5, 10, ... 60 dBZ.
COUNTS = (4, 3, 6)
BINS = sum(COUNTS)
QUANTILE = 0.9


class Bands(nn.Module):
    """Multinomial probabilities for intensity conditional on the echo group."""

    def __init__(self, size: int, hidden: int = 48) -> None:
        super().__init__()
        self.hidden = hidden
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.layers = nn.Sequential(
            nn.Linear(size, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, BINS),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        f = ((x - self.center) / self.scale).clamp(-7, 7)
        return self.layers(f).split(COUNTS, dim=1)


def distribution(groups: tuple[np.ndarray, ...], echo: np.ndarray) -> np.ndarray:
    """Recover a discrete density using the two nested exceedance probabilities."""
    low = echo[:, 0:1].clip(0, 1)
    high = np.minimum(low, echo[:, 1:2].clip(0, 1))
    return np.column_stack((groups[0] * (1 - low), groups[1] * (low - high), groups[2] * high))


def upper_range(probabilities: np.ndarray) -> np.ndarray:
    """Interpolate within measured 5 dBZ bins, preserve the mass at no echo."""
    cdf = probabilities.cumsum(1)
    k = np.minimum((cdf <= QUANTILE).sum(1), BINS - 1)
    index = np.arange(len(k))
    mass = probabilities[index, k]
    fraction = 1 - (cdf[index, k] - QUANTILE) / mass.clip(1e-7)
    quantile = np.where(k == 0, 0, 5 * (k + fraction.clip(0, 1)))
    strong = probabilities[:, 9:].sum(1)
    return np.column_stack([quantile, strong]).astype(np.float32)


@dataclass
class Strength:
    network: Bands
    info: dict

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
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
    def load(cls, path: Path) -> Strength:
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["version"] != VERSION or data["inventory"] != site_signature():
            raise ValueError("Incompatible echo model")
        net = Bands(len(data["state"]["center"]), data["hidden"])
        net.load_state_dict(data["state"])
        return cls(net.eval(), data["info"])

    @torch.inference_mode()
    def predict(self, x: np.ndarray, echo: np.ndarray) -> np.ndarray:
        result = np.empty((len(x), 2), np.float32)
        for j in range(0, len(x), 16384):
            part = slice(j, j + 16384)
            values = self.network(torch.from_numpy(x[part]))
            probs = tuple(a.softmax(1).numpy() for a in values)
            result[part] = upper_range(distribution(probs, echo[part]))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite reflectivity distribution")
        result[:, 1] = np.minimum(result[:, 1], echo[:, 1])
        return result

    def fields(self, valid: int, lead: int, raw: np.ndarray, echo: np.ndarray) -> dict[str, np.ndarray]:
        x = features("echo", raw, None, None, np.full(len(raw), valid), np.full(len(raw), lead, np.float32))
        result = self.predict(x, echo)
        result[:, 1] *= 100
        return {key: result[:, i] for i, key in enumerate(PRODUCTS) if key in self.info["products"]}
