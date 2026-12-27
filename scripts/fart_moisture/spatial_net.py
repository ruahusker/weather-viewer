"""Predict echo fractions from local weather and the surrounding air.

The outer patch is consumed by four finite convolutions. No pooling,
per-image normalization or padding is allowed. The result at a pixel is
independent of whether the evaluation is done in tiles or on an entire map.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_moisture.spatial_air import CONTEXT, DRIFT_COUNT, LOCAL, PROFILE_COUNT

DILATIONS = (1, 2, 4, 6)
MODES = ("point", "path", "field", "field_path")
HEADS = ("cover05", "cover20", "cover35", "cover45", "hit05", "hit20", "hit35", "hit45")
WIDTH = 32
ORIGIN = (-1.7, -3.0, -4.7, -6.0, -1.1, -2.3, -3.9, -5.0)


class Mixing(nn.Module):
    """Keep a direct central path and let a neighborhood modify it."""

    def __init__(self, distance: int, spatial: bool) -> None:
        super().__init__()
        self.spatial = spatial
        self.distance = distance
        if spatial:
            self.transform = nn.Conv2d(WIDTH, WIDTH, 3, dilation=distance)
        else:
            # A more flexible pointwise control with the same parameter
            # budget instead of giving all of the width to extra locations.
            hidden = (9 * WIDTH * WIDTH) // (2 * WIDTH + 1)
            self.transform = nn.Sequential(
                nn.Conv2d(WIDTH, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, WIDTH, 1)
            )
        self.mix = nn.Conv2d(WIDTH, WIDTH, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.mix(F.silu(self.transform(x)))
        if self.spatial:
            b = self.distance
            x = x[:, :, b:-b, b:-b]
        return x + v


class EchoField(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in MODES or sum(DILATIONS) != CONTEXT:
            raise ValueError("Unexpected echo context")
        self.mode = mode
        self.spatial = mode in ("field", "field_path")
        self.paths = mode in ("path", "field_path")
        self.encoder = nn.Sequential(nn.Conv2d(PROFILE_COUNT, WIDTH, 1), nn.SiLU())
        self.body = nn.Sequential(*(Mixing(d, self.spatial) for d in DILATIONS))
        self.reader = nn.Sequential(
            nn.Conv2d(WIDTH + len(LOCAL) + DRIFT_COUNT, 64, 1),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Conv2d(64, 48, 1),
            nn.SiLU(),
            nn.Conv2d(48, len(HEADS), 1),
        )
        with torch.no_grad():
            self.reader[-1].bias.copy_(torch.tensor(ORIGIN))

    def forward(
        self, context: torch.Tensor, local: torch.Tensor, travel: torch.Tensor
    ) -> torch.Tensor:
        if (
            context.shape[2] != local.shape[2] + 2 * CONTEXT
            or context.shape[3] != local.shape[3] + 2 * CONTEXT
            or local.shape[2:] != travel.shape[2:]
        ):
            raise ValueError("Mismatch between local features and halo")
        if not self.spatial:
            context = context[:, :, CONTEXT:-CONTEXT, CONTEXT:-CONTEXT]
        x = self.body(self.encoder(context))
        y = torch.cat(
            (x, local, travel if self.paths else torch.zeros_like(travel)), dim=1
        )
        return self.reader(y)


def bounded(p: torch.Tensor) -> torch.Tensor:
    """Keep higher thresholds nested and all area fractions below their hit rates."""
    a, b = p.chunk(2, dim=1)

    def sequence(x: torch.Tensor) -> torch.Tensor:
        bands = x.unbind(dim=1)
        values = [bands[0]]
        for b in bands[1:]:
            values.append(torch.minimum(values[-1], b))
        return torch.stack(values, dim=1)

    a = sequence(a)
    b = torch.maximum(sequence(b), a)
    return torch.cat((a, b), dim=1)
