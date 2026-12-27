"""Compact, bounded surface postprocessors for offline tests on the Mac.

Each method adjusts the same forecast a little. The single-variable method
sees only its own forecast and lead. Added methods see the same surface fields,
then the above-ground column, then its evolution from three hours earlier.
There are no station identifiers, future measurements or display-only levels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.plains.products import rh
from scripts.fart_moisture.surface_pairs import COLUMNS

METHODS = ("scalar", "surface", "profile", "tendency")
FIELDS = ("temp", "dew", "u", "v", "speed", "peak", "mslp", "pop", "qpf")
SELECT = np.array([COLUMNS.index(k) for k in FIELDS])
LIMITS = (6.0, 6.0, 6.0, 6.0, 5.0, 7.0, 6.0, 2.0, 1.6)
UNIT = (4.0, 4.0, 4.0, 4.0, 3.0, 4.0, 3.0, 1.0, 1.0)
PRESSURE = np.array([925.0, 850.0, 700.0, 500.0, 400.0], "f")


def vertical(ground: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Pressure and geometric height must both put the level above terrain."""
    if upper.shape[-2:] != (5, 5) or ground.shape != (*upper.shape[:-2], 6):
        raise ValueError("Incompatible atmospheric arrays")
    ok = (PRESSURE < ground[..., 0:1]) & (upper[..., 4] > ground[..., 5:6])
    x = np.where(ok[..., None], upper, 0.0)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite above-ground weather")
    t, d, u, v, z = np.moveaxis(x, -1, 0)
    h = rh(t, d)
    dz = z - ground[..., 5:6]
    lapse = (ground[..., 1:2] - t) * 1000.0 / np.maximum(200.0, dz)
    shear = np.hypot(u - ground[..., 3:4], v - ground[..., 4:5])
    values = np.stack((t, h, u, v, lapse, shear), axis=-1)
    return np.concatenate(
        (ok[..., None], np.where(ok[..., None], values, 0.0)), axis=-1
    ).astype("f")


def design(
    lead: np.ndarray,
    valid: np.ndarray,
    pred: np.ndarray,
    field: np.ndarray,
    previous: np.ndarray,
    ground: np.ndarray,
    upper: np.ndarray,
    method: str,
) -> np.ndarray:
    if method not in METHODS:
        raise ValueError("Unknown surface trial")
    shape = pred.shape[:-1]
    n = shape[0]
    if len(shape) != 2 or lead.shape != (n,) or valid.shape != (n,):
        raise ValueError("Forecast history must be hourly and collocated")

    def spread(v: np.ndarray) -> np.ndarray:
        return np.broadcast_to(v[:, None], shape)

    lead = spread(lead.astype("f"))
    if method == "scalar":
        features = pred[..., SELECT].copy()
        features[..., 7] = np.log(
            features[..., 7].clip(0.001) / np.maximum(0.001, 1.0 - features[..., 7])
        )
        features[..., 8] = np.log1p(features[..., 8] * 1000.0)
        return np.concatenate((lead[..., None], features), axis=-1)
    season = spread((valid / 365.2425 / 24 * 2 * np.pi).astype("f"))
    time = spread(((valid % 24) * np.pi / 12).astype("f"))
    g = ground[:, -1]
    v = np.stack(
        (
            lead,
            np.cos(time),
            np.sin(time),
            np.cos(season),
            np.sin(season),
            g[..., 0],
            g[..., 5],
            field[..., 0] - field[..., 1],
            np.sqrt(field[..., 10]),
            np.sqrt(pred[..., 12]),
            np.log1p(pred[..., 12] * 1000.0),
            np.sqrt(field[..., 10] * field[..., 11]),
        ),
        axis=-1,
    )
    parts = [v, field]
    if method in ("profile", "tendency"):
        now = vertical(g, upper[:, -1])
        parts.append(now.reshape(*shape, -1))
    if method == "tendency":
        then = vertical(ground[:, 0], upper[:, 0])
        common = (now[..., 0] > 0) & (then[..., 0] > 0)
        delta = np.where(common[..., None], now[..., 1:] - then[..., 1:], 0.0)
        parts.extend((field[..., :9] - previous[..., :9], delta.reshape(*shape, -1)))
    data = np.concatenate(parts, axis=-1)
    if not np.isfinite(data).all():
        raise ValueError("Missing forecast inputs")
    return data.astype("f", copy=False)


def matrix(path: Path, method: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        pred = z["pred"]
        if tuple(z["columns"]) != COLUMNS or not np.array_equal(
            z["issue"] + z["lead"], z["valid"]
        ):
            raise ValueError("Inconsistent station matrix")
        keys = ("lead", "valid", "pred", "field", "previous", "ground", "upper")
        vectors = [z[k] if k != "pred" else pred for k in keys]
        # Limit peak RSS during column transformations.
        out = []
        for i in range(0, len(pred), 64):
            out.append(design(*(x[i : i + 64] for x in vectors), method))
    return np.concatenate(out), pred


class Residual(nn.Module):
    """Local MLP with a genuinely independent scalar/lead control."""

    def __init__(self, n: int, width: int, method: str) -> None:
        super().__init__()
        self.method = method
        self.width = width
        if method == "scalar":
            if n != 1 + len(FIELDS):
                raise ValueError("Incorrect single-field predictors")
            self.affine = nn.Parameter(torch.zeros(len(FIELDS), 6))
        else:
            self.hidden = nn.Sequential(
                nn.Linear(n, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, len(FIELDS)),
            )
            nn.init.zeros_(self.hidden[-1].weight)
            nn.init.zeros_(self.hidden[-1].bias)
        self.register_buffer("limits", torch.tensor(LIMITS))
        self.register_buffer("unit", torch.tensor(UNIT))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.method == "scalar":
            h = x[:, :1]
            f = x[:, 1:]
            a, b, c, d, e, g = self.affine.unbind(1)
            raw = a + b * h + c * f + d * h * f + e * h.square() + g * f.square()
        else:
            raw = self.hidden(x)
        return torch.tanh(raw) * self.limits

    def objective(
        self,
        x: torch.Tensor,
        prior: torch.Tensor,
        y: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        diff = self(x)
        errors = (prior[:, :7] + diff[:, :7] - y[:, :7]) / self.unit[:7]
        # Smooth absolute error for the scalar fields and joint vector error for wind.
        linear = torch.sqrt(errors.square() + 0.025)
        magnitude = torch.sqrt(errors[:, 2:4].square().sum(1, keepdim=True) + 0.025)
        linear = torch.cat(
            (linear[:, :2], magnitude.expand(-1, 2) * 0.5, linear[:, 4:]), 1
        )
        wet = prior[:, 7].clamp(0.0005, 0.9995)
        lp = torch.log(wet) - torch.log1p(-wet) + diff[:, 7]
        probability = (
            F.binary_cross_entropy_with_logits(lp, y[:, 7], reduction="none") * 4.0
        )
        # Tweedie deviance up to constants at power 1.5 targets the conditional
        # mean. The fixed trace offset prevents singular scores on dry hours.
        anchor = prior[:, 8] + 0.0005
        rate = (anchor * torch.exp(diff[:, 8])).clamp(0.0005, 8.0005)
        amount = (torch.sqrt(rate) + (y[:, 8] + 0.0005) / torch.sqrt(rate)) * 4.0
        costs = torch.cat((linear, probability[:, None], amount[:, None]), dim=1)
        error = (costs * available).sum(0) / available.sum(0).clamp_min(1.0)
        return error.sum() + 0.02 * torch.mean(diff.square())


def apply(pred: np.ndarray, raw: np.ndarray, strength: float = 1.0) -> np.ndarray:
    if (
        not 0 <= strength <= 1
        or pred.shape[:-1] != raw.shape[:-1]
        or raw.shape[-1] != len(FIELDS)
    ):
        raise ValueError("Unknown residual or blend")
    if not np.isfinite(raw).all() or np.any(abs(raw) > np.asarray(LIMITS) + 0.0001):
        raise ValueError("Correction outside support")
    if not strength:
        return pred.copy()
    corrected = pred.copy()
    corrected[..., :7] += raw[..., :7]
    corrected[..., 0] = corrected[..., 0].clip(-85.0, 132.0)
    corrected[..., 1] = np.maximum(
        -95.0, np.minimum(corrected[..., 1], np.minimum(93.0, corrected[..., 0]))
    )
    corrected[..., 4] = np.maximum(
        np.hypot(corrected[..., 2], corrected[..., 3]), corrected[..., 4]
    )
    corrected[..., 5] = np.maximum(corrected[..., 4], corrected[..., 5])
    corrected[..., 6] = corrected[..., 6].clip(-70.0, 75.0)
    p = pred[..., 7]
    ratio = np.exp(raw[..., 7])
    corrected[..., 7] = p * ratio / (1.0 - p + p * ratio)
    corrected[..., 12] = ((pred[..., 12] + 0.0005) * np.exp(raw[..., 8]) - 0.0005).clip(
        0.0, 8.0
    )
    return pred + strength * (corrected - pred)
