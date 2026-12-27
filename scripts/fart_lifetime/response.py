"""Conditional echo hazards from FART weather, with and without airflow.

The eight heads describe current exceedance and the chance of reaching
20 dBZ for each previous intensity bin. No bin or observed echo is an
input. The model is shared at every hour and location.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.fart_moisture import echo_response, echo_training, storm_labels

HEADS = ("p5", "p20", "new", "intensify", "stay", "arrive", "deepen", "survive")
MODES = ("field", "supply")
SKIP = {"anchor20", "near20", "near35"}
WHERE = tuple(storm_labels.COLUMNS.index(k) for k in echo_training.COLUMNS)
POINT = tuple(i for i, k in enumerate(echo_training.COLUMNS[:15]) if k not in SKIP)
SUPPLY = tuple(i for i, k in enumerate(echo_training.COLUMNS) if k not in SKIP)
INDEX = {"field": POINT, "supply": SUPPLY}
# Cell-level log scores. Balance gradient sizes between rare formation,
# continuation and the two marginal tasks using fixed scales.
WEIGHT = (0.42, 1.20, 2.25, 3.2, 6.0, 2.25, 3.2, 6.0)
WIDTH = 16


def targets(tables: np.ndarray) -> np.ndarray:
    """Positive and eligible native cell counts per task, including partial motion."""
    if (
        tables.shape[-3:] != (2, 3, 3)
        or not np.isfinite(tables).all()
        or np.min(tables) < 0
        or np.max(tables.sum(axis=(-2, -1))) > 25.001
    ):
        raise ValueError("Invalid movement labels")
    point = tables[..., 0, :, :].sum(axis=-2)
    total = point.sum(axis=-1)
    event = tables[..., 2].reshape(*total.shape, 6)
    eligible = tables.sum(axis=-1).reshape(*total.shape, 6)
    positives = np.concatenate(
        [(point[..., 1] + point[..., 2])[..., None], point[..., 2:3], event], axis=-1
    )
    trials = np.concatenate([total[..., None], total[..., None], eligible], axis=-1)
    return np.stack([positives, trials], -1).astype("f", copy=False)


def logits(p: np.ndarray) -> np.ndarray:
    p = p.clip(0.0002, 0.9998)
    return np.log(p) - np.log1p(-p)


def features(raw: np.ndarray, hours: np.ndarray | int, mode: str) -> np.ndarray:
    """Identical transformation in training, paired forecasts and national maps."""
    if (
        raw.ndim != 2
        or raw.shape[1] != len(storm_labels.COLUMNS)
        or mode not in INDEX
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Unknown forecast features")
    weather = raw[:, WHERE].astype("f2")
    p20, p5 = weather[:, 0].astype("f"), weather[:, 1].astype("f")
    if np.any(p20 > p5) or np.any(p20 < 0) or np.any(p5 > 1):
        raise ValueError("Invalid weather probabilities")
    density = logits(p20)
    # The conditional logits start near plausible occurrence rates. Each
    # response can deviate from its own starting point independently.
    signal = (density + 3.18).clip(-4.5, 3.0)
    prior = (-4.68 + 0.68 * signal, -2.52 + 0.48 * signal, -0.06 + 0.35 * signal)
    offset = np.stack([logits(p5), density, *prior, *prior], axis=-1)
    base = echo_response.standardize(weather, np.ones(len(raw), bool))[:, INDEX[mode]]
    local = np.broadcast_to(np.asarray(hours) % 24, (len(raw),)).astype("f") * (
        np.pi / 12.0
    )
    clock = np.stack([np.cos(local), np.sin(local)], -1)
    out = np.concatenate([offset, base, clock], -1).astype("f", copy=False)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite input")
    return out


class Hazard(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        n = len(INDEX[mode]) + 2
        self.linear = nn.Linear(n, len(HEADS))
        self.pattern = nn.Sequential(
            nn.Linear(n, WIDTH), nn.Tanh(), nn.Linear(WIDTH, len(HEADS), bias=False)
        )
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.pattern[-1].weight)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        past = x[:, : len(HEADS)]
        signals = x[:, len(HEADS) :]
        residual = self.linear(signals) + self.pattern(signals)
        return past + 2.5 * torch.tanh(residual / 2.5), residual


def objective(
    output: torch.Tensor,
    residual: torch.Tensor,
    counts: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    # Counts are not fractions. Missing values therefore have zero likelihood
    # weight, including cases with no real previous cell of that intensity.
    positive = counts[:, :, 0]
    n = counts[:, :, 1]
    information = n * torch.nn.functional.softplus(output) - positive * output
    penalty = 0.0035 * n * residual.square()
    return torch.mean((information + penalty) * scale) / 25.0
