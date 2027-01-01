"""Launch-time rainwater analysis from simultaneous thermal images and radar.

NCR is a maximum reflectivity through the observed column. The liquid
estimate is a bulk proxy with uncertain vertical extent, melting-layer
contamination and air density. It must never be published as surface rain.
The regression estimates current water loading. It receives no forecast,
model precipitation, forecast lead or input from a later scan.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import pacific_imagery as geo
from . import pacific_spectrum as spec
from . import pacific_transport as tr

VERSION = "r38-liquid-1"
INTERCEPT = 8000.0
SCALE = 0.015


def moment(z: Tensor) -> Tensor:
    """Exponential drop spectra with D in mm. Convert observed dBZ to g/m³.

    Z = 720*N0*lambda^-7 and M = pi*1e-3*N0*lambda^-4. Use only
    resolved returns. Limit the influence of ice and severe cores by
    stopping at 45 dBZ. Preserve the missing-data mask separately.
    """
    c = math.pi * 0.001 * INTERCEPT * (1 / (720 * INTERCEPT)) ** (4 / 7)
    return torch.where(
        z >= 5, c * torch.exp(z.clamp(5, 45) * (math.log(10) * 0.4 / 7)), 0.0
    )


def metrics(raw: Tensor) -> Tensor:
    """Positive log-mass, square-root and mass regressions, and local contrast."""
    return torch.cat([F.softplus(raw[:, :3]), raw[:, 3:4].tanh()], 1)


def load(file: Path, device: str = "cpu") -> spec.Spectral:
    ck = torch.load(file, map_location="cpu", weights_only=True)
    if ck["version"] != VERSION or ck["architecture"] != spec.VERSION:
        raise ValueError("Wrong liquid analysis")
    model = spec.Spectral(multiband=True)
    model.load_state_dict(ck["model"])
    if not all(torch.isfinite(k).all() for k in model.state_dict().values()):
        raise ValueError("Invalid liquid values")
    return model.eval().to(device, memory_format=torch.channels_last)


@torch.inference_mode()
def satellite(net: spec.Spectral, thermal: np.ndarray) -> np.ndarray:
    """Current equivalent liquid at native 3 km spacing, zero innovation at missing pixels."""
    if thermal.ndim != 3 or thermal.shape[0] != 8 or not np.isfinite(thermal).all():
        raise ValueError("Invalid GOES scene")
    x = torch.from_numpy(thermal[None, :4])
    out = np.zeros_like(thermal[0])
    for i in range(0, len(out), 160):
        lo, hi = max(0, i - 32), min(len(out), i + 192)
        a = x[:, :, lo:hi].to(
            next(net.parameters()).device, memory_format=torch.channels_last
        )
        raw = metrics(net(a))[0, 0].cpu().numpy()
        out[i : i + 160] = raw[i - lo : i - lo + 160]
    return SCALE * np.expm1(out.clip(0, 5)) * thermal[7]


def synchronize(raw: tr.LaunchRadar, issue: int, velocity: np.ndarray) -> np.ndarray:
    """Move each site's observation to launch before combining overlapping beams.

    Velocity is in 3 km pixels per hour at the destination. Advect the
    radar mask along with the radar. Never drag a dry zero across the
    edge of a missing scan. Output retains the scene's 20 dBZ units.
    """
    raw.validate(issue)
    if velocity.shape != (2, geo.HEIGHT, geo.WIDTH) or not np.isfinite(velocity).all():
        raise ValueError("Unregistered initial radar motion")
    result = np.zeros_like(velocity, dtype="f")
    h, w = raw.frames.shape[-2:]
    for pos, obs, seconds in zip(
        raw.positions, raw.frames[1], raw.seconds[1], strict=True
    ):
        if not seconds:
            continue
        j, i = int(pos[0]) - geo.NORTH, int(pos[1]) - geo.WEST
        if j < 0 or i < 0 or j + h > geo.HEIGHT or i + w > geo.WIDTH:
            raise ValueError("Radar outside imagery halo")
        age = (issue * 3600 - int(seconds)) / 3600
        margin = math.ceil(np.abs(velocity).max() * age) + 1
        top, bottom = max(0, j - margin), min(geo.HEIGHT, j + h + margin)
        left, right = max(0, i - margin), min(geo.WIDTH, i + w + margin)
        disk = np.s_[top:bottom, left:right]
        y, x = np.mgrid[top:bottom, left:right].astype("f")
        dx, dy = velocity[(slice(None), *disk)] * age
        known = (obs > -100).astype("f")
        z = (obs.astype("f") / 20).clip(0, 3.5)
        dbz, valid = tr.sample(
            np.stack([z * known, known]), x - i - dx, y - j - dy, edge=False
        )
        best, cover = result[(slice(None), *disk)]
        np.maximum(best, np.where(valid >= 0.5, dbz / valid.clip(0.5), 0), out=best)
        np.maximum(cover, np.where(valid >= 0.5, valid, 0), out=cover)
    return result


def combine(proxy: np.ndarray, radar: np.ndarray) -> np.ndarray:
    """Apply the paired radar innovation after aligning both measurements."""
    if (
        radar.shape != (2, *proxy.shape)
        or not np.isfinite(radar).all()
        or not np.isfinite(proxy).all()
    ):
        raise ValueError("Unregistered launch radar")
    observed = moment(torch.from_numpy(radar[0] * 20)).numpy()
    valid = radar[1].clip(0, 1)
    weight = valid * ((tr.smooth(valid, 5) - 0.5) * 2).clip(0, 1)
    return (1 - weight) * proxy + weight * observed
