"""Conditional geographic likelihood for the position of observed reflectivity.

Hold the count inside every likelihood term fixed. The model therefore gains
nothing from simply forecasting more rain everywhere. A field constant over
the measured cells contributes exactly zero relative information.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import features, network

SOURCES = ("sky", "weather")
LEVELS = (5, 20, 35)
PRIMARY = 1
SEEDS = (61231, 61233, 61237)
EXPERIMENT = "share"
WIDTH = 32
SCALES = (32, 16, 8)
SCALE_WEIGHTS = (0.50, 0.35, 0.15)


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Dropout2d(0.04),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(width),
        )
        nn.init.constant_(self.net[-1].weight, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


def mean(v: torch.Tensor, mask: torch.Tensor, width: int) -> torch.Tensor:
    """Support-normalized local means, independent of future radar coverage."""
    if width % 2 != 1 or width < 1:
        raise ValueError("Odd kernel required")

    def pool(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=width, stride=1, padding=width // 2)

    return pool(mask * v) / pool(mask).clamp_min(1.0e-5)


class Share(nn.Module):
    """One relative position field per threshold. No wet-area prediction here."""

    def __init__(self, source: str, width: int = WIDTH) -> None:
        super().__init__()
        if source not in SOURCES or width < 4:
            raise ValueError(
                "Weather or weather with station and satellite observations"
            )
        self.source = source
        self.register_buffer(
            "enable",
            torch.from_numpy(network.sensor_mask(source))[: network.SKY][
                None, :, None, None
            ],
        )
        self.project = network.layer(network.SKY, width, 1)
        self.body = nn.Sequential(
            network.layer(width * 2, width, 1), Block(width), Block(width), Block(width)
        )
        self.loc = nn.Conv2d(width, len(LEVELS), 1, bias=False)
        nn.init.normal_(self.loc.weight, std=0.025)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] not in (network.SKY, network.TOTAL):
            raise ValueError("Weather layout")
        i = features.WX.index("valid")
        ok = x[:, i : i + 1]
        a = self.project(x[:, : network.SKY] * self.enable) * ok
        high = (a - mean(a, ok, 7)) * ok
        features_out = self.body(torch.cat((a, high), dim=1))
        # Bound the spatial log density and remove slow variations already
        # represented by the occurrence forecast. No sample or tile mean.
        z = self.loc(features_out)
        z = z - mean(z, ok, 21)
        return 2.5 * torch.tanh(0.4 * z) * ok


def terms(z: torch.Tensor, y: torch.Tensor, side: int) -> tuple:
    """Log density gain summed over rain cells and the matching wet count.

    Use overlapping windows at smaller scales. Missing and never-wet squares
    contribute neither loss nor target weight, including at the image edge.
    """
    if (
        side not in SCALES
        or y.shape != (len(z), 4, 32, 32)
        or z.shape[1:] != (3, 32, 32)
    ):
        raise ValueError("Spatial label grid")
    y = y.float()
    obs = torch.stack((y[:, 1:].sum(1), y[:, 2:].sum(1), y[:, 3]), 1)
    valid = y.sum(1, keepdim=True)

    # avg pooling followed by the area factor is a fixed-window sum.
    def area(v: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(v, side, side // 2) * (side * side)

    density = area(z.exp() * valid) / area(valid).clamp_min(1.0)
    observed = area(obs)
    gold = area(obs * z)
    raw = gold - observed * density.clamp_min(1.0e-7).log()
    return raw.sum((2, 3)), observed.sum((2, 3))


def objective(z: torch.Tensor, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    if h.shape != (len(z),):
        raise ValueError("Lead alignment")
    result = z.sum() * 0.0
    for side, scale in zip(SCALES, SCALE_WEIGHTS, strict=True):
        gain, events = terms(z, y, side)
        # Reduce dominance of large storms. Normalize by effective wet mass.
        w = (1.0 + 0.35 * (h >= 36).float())[:, None] / (events + 64.0).sqrt()
        info = (w * gain).sum(0) / (w * events).sum(0).clamp_min(1.0)
        result = result - scale * (0.20 * info[0] + 0.70 * info[1] + 0.10 * info[2])
    return result


def selection(rows: np.ndarray, h: np.ndarray) -> dict:
    if rows.shape != (len(h), 6) or not np.isfinite(rows).all():
        raise ValueError("Invalid spatial validation")
    out = {}
    for a, b in ((13, 35), (36, 60)):
        v = rows[(h >= a) & (h <= b)].astype("d").sum(0)
        if np.any(v[3:] <= 0):
            raise ValueError("No wet observations")
        out[str(b)] = (v[:3] / v[3:]).tolist()
    return {"gain": 0.35 * out["35"][1] + 0.65 * out["60"][1], "bands": out}
