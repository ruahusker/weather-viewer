"""Private Pacific echo probability and intensity network.

A small two-resolution convolutional decoder. The last layer separates
threshold probabilities from conditional intensity. No geographic coordinates,
site ID, noise texture, forecast from a different model, or rate floor.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import pacific_bands as bands
from . import pacific_lift as lift
from . import pacific_moisture as moisture
from . import pacific_spin as spin

VERSION = "r38-band-1"
EVENTS = (5, 20, 35)
WEIGHT = (2.0, 4.0, 9.0)
CONDITIONAL = (2.0, 1.65, 3.0)
LEVELS = (*EVENTS, 45)
TAIL_WEIGHTS = (2.0, 1.65, 3.0, 4.0)


def block(n: int, m: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(n, m, 3, padding=1, stride=stride, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


def up(z: Tensor) -> Tensor:
    return F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)


class BandNet(nn.Module):
    """Separate native satellite/radar detail from the evolving column context."""

    def __init__(
        self,
        width: int = 12,
        *,
        conditional: bool = False,
        distribution: bool = False,
        omit_wet: bool = False,
        parcels: bool = False,
        water: bool = False,
        omit_water: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.conditional = conditional or distribution
        self.distribution = distribution
        self.omit_wet = omit_wet
        self.parcels = parcels
        if (parcels and water) or (omit_water and not water):
            raise ValueError("Incompatible water diagnostics")
        self.water = water
        self.omit_water = omit_water
        self.detail = block(bands.FINE, width)
        self.medium = nn.Sequential(
            block(width, 2 * width, 2), block(2 * width, 2 * width)
        )
        self.local = block(2 * width, 2 * width, 2)
        self.inputs = bands.COARSE + (lift.CHANNELS if parcels else 0)
        if water:
            self.inputs += moisture.CHANNELS
        self.coupled = nn.Sequential(
            block(self.inputs + 2 * width, 3 * width), block(3 * width, 3 * width)
        )
        self.wide = nn.Sequential(
            block(3 * width, 4 * width, 2), block(4 * width, 4 * width)
        )
        self.low = nn.Sequential(
            block(7 * width, 3 * width), block(3 * width, 3 * width)
        )
        self.mid = block(5 * width, 2 * width)
        self.top = nn.Sequential(
            block(3 * width + bands.FINE, width), nn.Conv2d(width, 4, 1)
        )
        with torch.no_grad():
            prior = (
                [-0.9, -0.45, -1.3, -0.5] if conditional else [-0.9, -1.7, -2.6, -0.5]
            )
            if distribution:
                prior = [-0.9, -0.4, -1.25, -2.5]
            self.top[-1].bias.copy_(torch.tensor(prior))

    def forward(self, fine: Tensor, coarse: Tensor) -> Tensor:
        if coarse.shape[1] != self.inputs:
            raise ValueError("Atmospheric input layout does not match decoder")
        if self.omit_wet:
            # Controlled training ablation of column wet_logit_p only.
            # Preserve layer widths, weight initialization and all other channels.
            coarse = torch.cat(
                (coarse[:, :14], torch.zeros_like(coarse[:, 14:15]), coarse[:, 15:]),
                dim=1,
            )
        if self.omit_water:
            coarse = torch.cat(
                [
                    coarse[:, : bands.COARSE],
                    torch.zeros_like(coarse[:, bands.COARSE :]),
                ],
                1,
            )
        a = self.detail(fine)
        b = self.medium(a)
        c = self.coupled(torch.cat([self.local(b), coarse], 1))
        d = self.low(torch.cat([c, up(self.wide(c))], 1))
        e = self.mid(torch.cat([b, up(d)], 1))
        return self.top(torch.cat([fine, a, up(e)], 1))

    def forecast(self, fine: Tensor, coarse: Tensor) -> Tensor:
        if self.distribution:
            return exceedance(self(fine, coarse))
        return interpret(self(fine, coarse), conditional=self.conditional)


def exceedance(raw: Tensor) -> Tensor:
    """Four conditional survival probabilities, with a distinct 45 dBZ head."""
    weights = raw.new_tensor([math.log(w) for w in TAIL_WEIGHTS])[None, :, None, None]
    a, b, c, d = (raw - weights).sigmoid().chunk(4, dim=1)
    return torch.cat((a, a * b, a * b * c, a * b * c * d), 1)


def interpret(raw: Tensor, *, conditional: bool = False) -> Tensor:
    """Undo the training class weights and enforce nested exceedance levels."""
    weights = CONDITIONAL if conditional else WEIGHT
    a, b, c = [
        (raw[:, i : i + 1] - math.log(w)).sigmoid() for i, w in enumerate(weights)
    ]
    if conditional:
        # P(35) = P(5) P(20 | 5) P(35 | 20). The last head learns from
        # observed moderate and intense rain without the sea of dry pixels.
        b = a * b
        c = b * c
    else:
        b = torch.minimum(b, a)
        c = torch.minimum(c, b)
    return torch.cat([a, b, c, raw[:, 3:4].sigmoid() * 50 + 5], 1)


def load(path: Path, device: str = "cpu") -> BandNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["model_version"] != VERSION or ck["scene_version"] != bands.VERSION:
        raise ValueError("Wrong Pacific band release")
    if ck.get("parcels") and ck.get("lift_version") != lift.VERSION:
        raise ValueError("Wrong lift feature version")
    if ck.get("water") and (
        ck.get("water_version") != moisture.VERSION or ck.get("wave") != spin.VERSION
    ):
        raise ValueError("Wrong moisture or wind feature version")
    net = BandNet(
        int(ck["width"]),
        conditional=ck.get("conditional", False),
        distribution=ck.get("distribution", False),
        omit_wet=ck.get("omit_wet", False),
        parcels=ck.get("parcels", False),
        water=ck.get("water", False),
        omit_water=ck.get("omit_water", False),
    )
    net.hydro = ck.get("hydro")
    net.source = ck.get("source")
    net.load_state_dict(ck["model"])
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("Invalid Pacific band weights")
    return net.eval().to(device, memory_format=torch.channels_last)
