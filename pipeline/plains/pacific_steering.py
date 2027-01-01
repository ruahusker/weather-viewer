"""Learn small corrections to steering velocity along the rotating Pacific flow.

Estimate slow velocity errors and thermal development separately. The velocity
correction is applied during integration. Mixing the final image coordinates of
two independent motions can introduce folds and artificial rain streaks.
No forecast precipitation, target radar or other model fields are inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import pacific_airmass as air
from . import pacific_bands as bands
from . import pacific_front as pf
from . import pacific_spin as spin
from . import pacific_transport as tr

VERSION = "pacific-steering-1"
NY, NX = tr.HEIGHT // 2, tr.WIDTH // 2
CY, CX = pf.SIZE[0] // 2, pf.SIZE[1] // 2
Y0, X0 = pf.FIRST[0] // 2, pf.FIRST[1] // 2
PAD = (X0, NX - X0 - CX, Y0, NY - Y0 - CY)


def knots() -> np.ndarray:
    """Velocity estimates centered on the six 3-hour time intervals."""
    x = np.arange(19)
    time = np.arange(1.5, 19, 3)
    return np.stack([np.interp(x, time, row) for row in np.eye(6)], 1).astype("f")


def halo() -> np.ndarray:
    """Taper the correction to zero in the surrounding satellite halo."""
    y, x = np.indices((NY, NX), dtype="f")
    dist = np.minimum.reduce((y, x, NY - 1 - y, NX - 1 - x))
    return np.sin(np.pi / 2 * (dist / 8).clip(0, 1)) ** 2


class Velocity(nn.Module):
    """Bounded velocity increment and independent moving-cloud temperature change."""

    def __init__(self, width: int = 20, *, omit_water: bool = False) -> None:
        super().__init__()
        self.omit_water = omit_water
        w = width
        self.local = nn.Sequential(pf.block(air.CHANNELS, w), pf.block(w, w))
        self.mid = nn.Sequential(pf.block(w, w * 2, 2), pf.block(w * 2, w * 2))
        self.large = nn.Sequential(
            pf.block(w * 2, w * 3, 2), pf.block(w * 3, w * 3), pf.block(w * 3, w * 3)
        )
        self.decode = nn.Sequential(pf.block(w * 5, w * 2), pf.block(w * 2, w))
        self.movement = nn.Sequential(pf.block(w, w), nn.Conv2d(w, 2, 1))
        self.growth = nn.Sequential(pf.block(2 * w, w), nn.Conv2d(w, 2, 1))
        nn.init.zeros_(self.movement[-1].weight)
        nn.init.zeros_(self.movement[-1].bias)
        self.register_buffer("coeff", torch.from_numpy(knots()))
        self.register_buffer("taper", torch.from_numpy(halo()))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[1:] != (6, air.CHANNELS, CY, CX):
            raise ValueError("Expected six co-aligned cloud contexts")
        b = len(x)
        z = x.flatten(0, 1)
        if self.omit_water:
            z = torch.cat(
                [z[:, : air.MOIST.start], torch.zeros_like(z[:, air.MOIST])], 1
            )
        a = self.local(z)
        y = self.mid(a)
        d = self.decode(
            torch.cat(
                [y, F.interpolate(self.large(y), scale_factor=2, mode="nearest")], 1
            )
        )
        small = F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)
        change = self.growth(torch.cat([a, small], 1))
        # 2.1 cells/hr is approximately 7 m/s. Filter at scales
        # larger than individual bands before correcting the velocity.
        v = 2.1 * torch.tanh(self.movement(d))
        v = F.avg_pool2d(v, 5, 1, 2, count_include_pad=False)
        v = F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)
        v = F.pad(v, PAD, mode="replicate") * self.taper
        velocity = (self.coeff @ v.reshape(b, 6, -1)).reshape(b, 19, 2, NY, NX)
        growth = change.tanh().reshape(b, 6, 2, CY, CX) * 1.5
        return velocity, growth


def load(file: Path, device: str = "cpu") -> Velocity:
    ck = torch.load(file, weights_only=True, map_location="cpu")
    if ck["version"] != VERSION or ck["air"] != air.VERSION:
        raise ValueError("Unsupported velocity model")
    net = Velocity(ck["width"], omit_water=ck["omit_water"])
    net.load_state_dict(ck["model"])
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Non-finite wind model")
    return net.eval().to(device)


@torch.inference_mode()
def apply(model: Velocity, context: np.ndarray, wind: np.ndarray) -> tuple:
    """Correct winds at 12 km. The 3 km measurements are sampled only once."""
    if context.dtype != np.int8 or wind.shape != (19, 2, tr.HEIGHT, tr.WIDTH):
        raise ValueError("Unexpected steering inputs")
    features = torch.from_numpy(context[None]).float() / bands.SCALE
    increment, tendency = model(features.to(next(model.parameters()).device))
    dv = (
        F.interpolate(
            increment[0], scale_factor=2, mode="bilinear", align_corners=False
        )
        .cpu()
        .numpy()
    )
    corrected = wind + dv
    path = spin.transport(corrected)
    local = (
        F.interpolate(tendency[0], scale_factor=2, mode="bilinear", align_corners=False)
        .cpu()
        .numpy()
    )
    out = np.zeros_like(wind)
    for i, h in enumerate(pf.LEADS):
        for j in range(1, 4):
            out[h - 3 + j, :, pf.IND[0], pf.IND[1]] = (1 - j / 3) * out[
                h - 3, :, pf.IND[0], pf.IND[1]
            ] + (j / 3) * local[i]
    return corrected, path, out
