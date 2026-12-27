"""A small learned growth and erosion rule conditioned on the forecast atmosphere.

The learning signal comes directly from paired primary radar observations.
Train on rendered-echo decisions, including formation and dissipation. Keep
all dBZ at or above 35 from the previous trial unchanged. All diagnostic
probabilities are separate from the dBZ renderer.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_moisture.echo_training import COLUMNS, FINE

ORIGIN = np.array(
    [
        0.15,
        0.32,
        0.03,
        0.28,
        0.52,
        0.12,
        0.15,
        0.22,
        0.06,
        0.18,
        0.013,
        0.03,
        0.25,
        55.0,
        10.0,
        50.0,
        0.0,
        24.0,
        14.0,
        0.46,
        0.56,
        0.4,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.95,
        5.0,
        0.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        500.0,
    ],
    "f",
)
SCALE = np.array(
    [
        0.003,
        0.01,
        0.003,
        0.008,
        0.015,
        0.004,
        0.003,
        0.008,
        0.005,
        0.004,
        0.0005,
        0.002,
        1.0,
        25.0,
        15.0,
        25.0,
        0.32,
        20.0,
        15.0,
        0.22,
        0.22,
        0.24,
        0.01,
        0.014,
        0.01,
        0.001,
        0.018,
        0.32,
        6.0,
        0.01,
        2.0,
        0.025,
        0.03,
        0.025,
        0.006,
        0.015,
        0.005,
        1000.0,
    ],
    "f",
)
TAGS = ("point", "column", "flow")


def standardize(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if (
        x.shape != (*mask.shape, len(COLUMNS))
        or not np.isfinite(x).all()
        or len(ORIGIN) != len(COLUMNS)
        or len(SCALE) != len(COLUMNS)
        or np.any(x[..., :12] < 0)
    ):
        raise ValueError("Unexpected weather feature")
    # Use logs for very skewed probabilities and water amounts. Set an exact
    # zero on masked cells. No station- or date-specific fitted constants.
    out = (x.astype("f") - ORIGIN) / SCALE
    out[..., :12] = np.log(
        (x[..., :12].astype("f") + SCALE[:12]) / (ORIGIN[:12] + SCALE[:12])
    )
    out[..., 12:] = out[..., 12:].clip(-3.0, 3.0)
    out[~mask.astype(bool)] = 0.0
    return np.clip(out, -6.0, 4.0)


def active(mode: str) -> np.ndarray:
    if mode not in TAGS:
        raise ValueError("Unspecified atmospheric response")
    ids = np.arange(len(COLUMNS))
    if mode == "point":
        return ids <= 14
    if mode == "column":
        return (ids < 30) | (ids == 37)
    return np.ones(len(ids), bool)


class Response(nn.Module):
    """Read 15 km predictors, with a separate branch for native texture."""

    def __init__(self, mode: str, hidden: int = 0) -> None:
        super().__init__()
        if not 0 <= hidden <= 32:
            raise ValueError("Invalid hidden width")
        self.mode = mode
        self.hidden = hidden
        self.register_buffer("keep", torch.from_numpy(active(mode).astype("f")))
        self.adjust = nn.Linear(len(COLUMNS), 4)
        if hidden:
            self.extra = nn.Sequential(
                nn.Linear(len(COLUMNS), hidden),
                nn.Tanh(),
                nn.Linear(hidden, 4, bias=False),
            )
            nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)
        self.texture = nn.Parameter(torch.zeros(4))

    def parameters_at(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        v = x * self.keep
        y = self.adjust(v)
        if self.hidden:
            y = y + self.extra(v)
        a, b, c, d = y.unbind(-1)
        base = 1.72 * v[..., 0] + 0.13 * v[..., 1] - 0.17
        growth = base + 1.7 * torch.tanh(a)
        limit = 0.74 + 1.1 * torch.tanh(b)
        # Limit saturation, of particular importance on the trailing side of
        # a storm. No history of prior randomized rain is needed.
        mean = limit - F.softplus(limit - growth, beta=1.9)
        texture = 1.0 + 0.68 * torch.tanh(c)
        focus = 0.18 + 0.5 * torch.tanh(d)
        return torch.stack((mean * mask, texture * mask, focus * mask, mask), dim=-1)

    def dbz(self, params: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """Interpolate through the weak and moderate echo thresholds."""
        w = 1.0 / params[..., 3].clamp_min(0.0001)
        a = params[..., 0] * w
        amp = params[..., 1] * w
        focus = params[..., 2] * w
        local, band, force, sharp, old = pixels.unbind(-1)
        local, band = local / 32.0, band / 32.0
        force, sharp, old = force / 56.0, sharp / 2.0, old / 2.0
        mix, control, detail, previous = torch.tanh(self.texture).unbind()
        shape = local + (0.46 + 0.45 * mix) * (band - local)
        score = (
            a
            + amp * shape
            + 0.25 * control * local
            + (0.28 + 0.55 * detail) * force
            + focus * (sharp / 24.0)
            + (0.14 + 0.56 * previous) * (old / 20.0 - 0.45)
        )
        # Preserve a continuous transition into stronger echoes. The new
        # branch is strictly below 35 dBZ, with unit derivative at zero
        # after conversion from a normalized score to 8 dBZ per unit.
        u = ((old - 20.0) / 15.0).clamp(0.0, 1.0)
        anchor = u * u * (3.0 - 2.0 * u)
        body = (
            20.0
            + 8.0 * torch.minimum(score, torch.zeros_like(score))
            - 15.0 * torch.expm1(-score.clamp_min(0.0) * (8.0 / 15.0))
        )
        return body + anchor * (old - body)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, pixels: torch.Tensor
    ) -> torch.Tensor:
        if (
            x.ndim != 4
            or x.shape[1:] != (25, 25, len(COLUMNS))
            or x.shape[:-1] != mask.shape
            or pixels.shape != (len(x), 105, 105, len(FINE))
        ):
            raise ValueError("Expected 15 km and 3 km input fields")
        y = self.parameters_at(x, mask)
        # Crop on fixed forcing centers. The unmasked denominator keeps
        # these weights equivalent to the national interpolation.
        fine = F.interpolate(
            y.permute(0, 3, 1, 2),
            scale_factor=5.0,
            mode="bilinear",
            align_corners=False,
        )
        return self.dbz(fine[:, :, 10:115, 10:115].permute(0, 2, 3, 1), pixels)
