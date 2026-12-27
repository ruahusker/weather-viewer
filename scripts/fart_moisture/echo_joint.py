"""Fit the joint radar outcome at two instants with fixed forecast inputs.

Both observations are targets. Only FART weather available to one forecast
frame enters the network. Bound the contingency table by its marginals and
order the thresholds exactly. Unlike an image loss, the multinomial score
can distinguish an uncertain shower from a confident forecast of dry air.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.fart_moisture import echo_response, echo_training

LEVELS = (5, 20)
EVENTS = ("dry", "new", "clear", "continue")
IGNORE = {"anchor20", "near20", "near35"}
GROUPS = {
    "point": tuple(range(15)),
    "column": (*range(30), 37),
    "path": tuple(range(38)),
}


def columns(group: str) -> list[int]:
    """Only fields obtainable without rerunning any earlier echo experiment."""
    return [i for i in GROUPS[group] if echo_training.COLUMNS[i] not in IGNORE]


def features(raw: np.ndarray, group: str) -> np.ndarray:
    """Baseline logits followed by FART weather. No radar labels."""
    if raw.ndim != 2 or raw.shape[1] != len(echo_training.COLUMNS):
        raise ValueError("Expected forecast points")
    x = raw.copy()
    for j, key in enumerate(echo_training.COLUMNS):
        if key in IGNORE:
            x[:, j] = 0
    a, b = x[:, 1].astype("f"), x[:, 0].astype("f")
    if np.any(a > 1) or np.any(b > a):
        raise ValueError("Inconsistent forecast probabilities")
    absolute = np.clip(a, 0.0002, 0.9998)
    conditional = ((b + 0.00001) / (a + 0.0002)).clip(0.0002, 0.9998)
    q = np.stack((absolute, conditional), -1)
    scaled = echo_response.standardize(x, np.ones(len(x), bool))
    return np.concatenate(
        [np.log(q) - np.log1p(-q), scaled[:, columns(group)]], axis=-1
    )


def targets(radar: np.ndarray) -> np.ndarray:
    """15 km blocks aligned to grid centers 14, 19, ..., 114 of a radar tile."""
    if (
        radar.ndim != 4
        or radar.shape[1:] != (2, 105, 105)
        or radar.dtype != np.int8
        or radar.min() < -1
        or radar.max() > 4
    ):
        raise ValueError("Expected two categorical observations")
    past, now = radar[:, 0], radar[:, 1]
    valid = (past >= 0) & (now >= 0)
    counts = []
    for intensity in (1, 2):
        event = (past >= intensity).astype("i1") * 2 + (now >= intensity)
        table = []
        for i in range(4):
            flags = valid & (event == i)
            table.append(flags.reshape(-1, 21, 5, 21, 5).sum((2, 4), dtype="uint8"))
        counts.append(np.stack(table, -1))
    return np.stack(counts, -2)


def probabilities(offset: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Positive association with exact present and preceding area marginals."""
    delta = 1.45 * torch.tanh(prediction[:, :2] / 1.45)
    change = 1.60 * torch.tanh(prediction[:, 2:4] / 1.60)
    logits = offset + delta

    def nested(z: torch.Tensor) -> torch.Tensor:
        f = torch.sigmoid(z)
        return torch.stack((f[:, 0], f[:, 0] * f[:, 1]), -1)

    b = nested(logits)
    a = nested(logits + change)
    c = torch.sigmoid(prediction[:, 4:6])
    both = (1 - c) * a * b + c * torch.minimum(a, b)
    # The joint and the union at 20 dBZ must each be subsets of those
    # at 5 dBZ, even when persistence depends strongly on intensity.
    weak = both[:, 0]
    union = a[:, 0] + b[:, 0] - weak
    lower = a[:, 1] + b[:, 1] - union
    moderate = torch.minimum(weak, torch.maximum(lower, both[:, 1]))
    both = torch.stack((weak, moderate), -1)
    # Order the joint events consistently with the observed category codes.
    return torch.stack((1 - a - b + both, b - both, a - both, both), -1)


class Joint(nn.Module):
    def __init__(self, group: str, hidden: int = 12):
        super().__init__()
        if hidden < 0 or hidden > 64:
            raise ValueError("Unexpected model width")
        width = len(columns(group))
        self.net = (
            nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 6))
            if hidden
            else nn.Sequential(nn.Linear(width, 6))
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.net(inputs[:, 2:])
        return probabilities(inputs[:, :2], output), output


def loss(
    joint: torch.Tensor, prediction: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    # A proper log score for both area and change, plus shrinkage toward
    # uncorrected area and no temporal change. Each native observed cell
    # contributes once, including clear days with no radar return.
    deviance = -torch.sum(counts * torch.log(torch.clamp_min(joint, 1e-8)), dim=-1)
    present = joint[:, :, 1] + joint[:, :, 3]
    detected = counts[:, :, 1] + counts[:, :, 3]
    missed = counts[:, :, 0] + counts[:, :, 2]
    margin = -detected * torch.log(present.clamp_min(1e-8)) - missed * torch.log(
        (1 - present).clamp_min(1e-8)
    )
    ll = deviance + 0.8 * margin
    return (ll[:, 0] + 1.55 * ll[:, 1]).sum() / counts[:, 0].sum().clamp_min(
        1
    ) + 0.009 * prediction.square().mean()
