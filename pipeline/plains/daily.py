"""Observation-trained probabilities and expected new snow over trailing 24 h.

Use only this model's calibrated hourly forecasts. No rain/snow ratio or
external precipitation analysis is an input. The amount expectation is the
integral of a discrete conditional distribution learned from snow boards.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import Tensor, nn

from .coverage import HORIZON
from .history_buffer import HistoryBuffer
from .products import DAILY
from .training import site_signature

SNOW = (0.1, 1.0, 3.0, 6.0, 10.0)
WATER = (0.01, 0.25, 0.50, 1.0, 2.0)
NCLASSES = len(SNOW) + 1
VERSION = 1


def hourly(surface: np.ndarray, upper: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    """Summarize trajectories, including the warmest above-ground 925–700 mb anchor."""
    t, dew, spread = surface[..., 0], surface[..., 1], surface[..., 9]
    pop, amount, snow, thunder = (surface[..., i] for i in range(10, 14))
    liquid = pop * amount
    inside = upper[..., :3, 4] > elevation[..., None]
    warm = np.where(inside, upper[..., :3, 0], -85.0).max(-1)
    # Soft interaction features, not a precipitation-type decision. The network
    # also gets the raw phase probabilities and forecast thermodynamic states.
    cold = expit((33 - t) / (0.8 + spread)) * expit((1 - warm) / 2.5)
    return np.stack(
        (
            liquid,
            pop,
            snow,
            thunder,
            t,
            dew,
            warm,
            upper[..., 2, 0],
            spread,
            surface[..., 4],
            surface[..., 6],
            surface[..., 7],
            liquid * cold,
            liquid * t,
            liquid * warm,
            liquid * dew,
            liquid * amount,
            surface[..., 14],
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def summarize(values: np.ndarray, lead: int) -> np.ndarray:
    """Fixed features of the 24 hourly states ending at the requested lead."""
    if not 24 <= lead <= HORIZON or len(values) != 24:
        raise ValueError("Expected exactly 24 forecast hours")
    sums = values.sum(0)
    low, high = values.min(0), values.max(0)
    amount = sums[:, :1]
    # Only use predictors present at every issuance time. No local-hour
    # indicator: most verification windows end in the morning.
    parts = [
        np.log1p(sums[:, :4] * (20, 1, 1, 3)),
        sums[:, 4:12] / 24,
        np.log1p(20 * sums[:, 12:13]),
        sums[:, 13:17] / (0.01 + amount),
        sums[:, 17:18] / 24,
        np.log1p(high[:, :4] * (100.0, 10.0, 10.0, 10.0)),
        high[:, 4:11],
        np.log1p(100 * high[:, 12:13]),
        low[:, 4:11],
        values[-1, :, 10:11] - values[0, :, 10:11],
        np.full_like(amount, (lead - 24.0) / 24),
    ]
    for i in (0, 8, 16):
        block = values[i : i + 8, :, :4].sum(0)
        parts.append(np.log1p(block * (25.0, 1.0, 1.0, 5.0)))
    return np.concatenate(parts, axis=-1).astype(np.float32)


class Distribution(nn.Module):
    """Two categorical distributions with ordered exceedance probabilities."""

    def __init__(self, width: int, hidden: int = 40) -> None:
        super().__init__()
        self.width, self.hidden = width, hidden
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("snow_mean", torch.zeros(NCLASSES))
        self.layers = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, 2 * NCLASSES),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(((x - self.center) / self.scale).clamp(-6, 6)).unflatten(-1, (2, NCLASSES))

    def probabilities(self, x: Tensor) -> Tensor:
        bins = self(x).softmax(-1)
        snow, water = bins.unbind(-2)
        return torch.stack(
            (
                (snow * self.snow_mean).sum(-1),
                snow[..., 2:].sum(-1),
                snow[..., 3:].sum(-1),
                water[..., 3:].sum(-1),
                water[..., 4:].sum(-1),
            ),
            dim=-1,
        )


@dataclass
class Daily:
    net: Distribution
    info: dict

    @classmethod
    def load(cls, path: Path) -> Daily:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != VERSION or checkpoint["inventory"] != site_signature():
            raise ValueError("Incompatible 24 h forecast weights")
        model = Distribution(checkpoint["width"], checkpoint["hidden"])
        model.load_state_dict(checkpoint["state"])
        products = checkpoint["info"].get("products", {})
        if any(k not in DAILY or DAILY.index(k) != v for k, v in products.items()):
            raise ValueError("Invalid daily output channels")
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError("Invalid daily network state")
        if (model.scale <= 0).any() or (model.snow_mean.diff() < 0).any():
            raise ValueError("Invalid daily scaling or amount bins")
        return cls(model.eval(), checkpoint["info"])

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "width": self.net.width,
                "hidden": self.net.hidden,
                "state": self.net.state_dict(),
                "info": self.info,
            },
            tmp,
        )
        tmp.replace(path)

    @torch.inference_mode()
    def predict(self, data: np.ndarray) -> np.ndarray:
        return self.net.probabilities(torch.from_numpy(data)).numpy()


class Rolling:
    """Only keep the latest day, summarizing in chunks to bound peak memory."""

    def __init__(self, model: Daily | None, *, scratch: Path | None = None) -> None:
        self.model = model
        self.past = deque(maxlen=24 if model else 6)
        self.buffer = HistoryBuffer(scratch, self.past.maxlen) if scratch else None
        self.next_hour = 1

    def append(self, h: int, surface: np.ndarray, upper: np.ndarray, elevation: np.ndarray) -> dict:
        if h != self.next_hour:
            raise ValueError("Daily guidance requires consecutive forecast hours")
        self.next_hour += 1
        new = hourly(surface, upper, elevation)
        self.past.append(self.buffer.put(new) if self.buffer else new)
        del new
        if h < 24 or not self.model:
            return {}
        output = np.empty((len(surface), 5), dtype=np.float32)
        for i in range(0, len(surface), 8192):
            block = slice(i, i + 8192)
            x = summarize(np.stack([v[block] for v in self.past]), h)
            output[block] = self.model.predict(x)
        if not np.isfinite(output).all():
            raise ValueError("Invalid daily guidance")
        keys = self.model.info["products"]
        return {name: output[:, idx] * (1 if idx == 0 else 100) for name, idx in keys.items()}
