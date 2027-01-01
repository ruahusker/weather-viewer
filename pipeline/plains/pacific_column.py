"""Pacific shadow integration with bounded, vertically tapered marine increments.

Start from r37's launch analysis. Feed each predicted marine increment back
through the atmospheric step before predicting the next hour. No later
measurements enter this free forecast. The visible pressure, wind, upper
air and accumulation fields remain separate from these private diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

LEADS = tuple(range(19))
SURFACE = (0, 3, 4)
VERSION = "r38-column-a"


@dataclass(frozen=True)
class Column:
    state: Tensor
    wet: Tensor
    sat: Tensor


def steering(grid, change: Tensor, ocean: Tensor) -> Tensor:
    """Estimate a partial balanced wind response to a broad pressure increment.

    Pressure is in hPa, wind in m/s. Smooth on ~100 km before taking pressure
    gradients, include the change of longitude scale with latitude on this
    quasi-Cartesian grid, and limit the response near a single report.
    """
    lat, lon = grid.latlon()
    lat = change.new_tensor(lat)
    lon = change.new_tensor(lon)
    f = (1.45842e-4 * torch.sin(torch.deg2rad(lat))).clamp_min(6.0e-5)
    cross = -torch.deg2rad(lon - grid.lon0) * torch.sin(torch.deg2rad(lat))
    flat = change.flatten(0, 1)
    smooth = F.avg_pool2d(F.avg_pool2d(flat, 5, 1, 2), 5, 1, 2)
    p = smooth[:, 0] * 100
    dx = (torch.roll(p, -1, -1) - torch.roll(p, 1, -1)) / (2 * grid.dx_m)
    dy = (torch.roll(p, -1, -2) - torch.roll(p, 1, -2)) / (2 * grid.dy_m) + cross * dx
    balanced = torch.stack([-dy, dx], 1) / (1.18 * f)
    # Partial, limited adjustment. Mixing measured wind and pressure
    # increments allows departure from balance within the boundary layer.
    shift = 0.65 * smooth[:, 1:3] + 0.35 * balanced
    scale = (shift.square().sum(1, keepdim=True) + 1.0e-6).sqrt()
    shift = shift * (8 / scale.clamp_min(8)) * ocean
    return shift.reshape(*change.shape[:2], 2, *p.shape[-2:])


@torch.inference_mode()
def integrate(
    core,
    background: Tensor,
    constrained: Tensor,
    ctx: Tensor,
    issue: Tensor,
    weight: np.ndarray,
) -> Column:
    """Advance 18 one-hour steps. Relax toward *increments*, never stack them."""
    if (
        background.ndim != 5
        or background.shape[1:3] != (19, 27)
        or constrained.shape != background.shape
    ):
        raise ValueError("Expected matching F00-18 atmospheric trajectories")
    if weight.shape != background.shape[-2:] or not (
        np.isfinite(weight).all() and weight.min() >= 0 and weight.max() <= 1
    ):
        raise ValueError("Invalid Pacific ocean weights")
    ocean = background.new_tensor(weight)[None, None]
    surface = constrained[:, :, SURFACE] - background[:, :, SURFACE]
    shift = steering(core.grid, surface, ocean)
    z = background[:, 0].clone()
    z[:, SURFACE] = constrained[:, 0, SURFACE]
    states = [z]
    wet = [torch.zeros_like(z[:, :1])]
    sat = [torch.zeros_like(z[:, :2])]
    for h in LEADS[1:]:
        advanced, wl, sl = core.step(z, ctx, issue + h, float(h), dt_hours=1.0)
        ref = background[:, h]
        # Give the regional run exact national boundaries, and keep the
        # published r37 surface as the moving lower boundary in the interior.
        z = ref + (advanced - ref) * ocean
        z[:, SURFACE] = constrained[:, h, SURFACE]
        for c, frac in ((9, 0.82), (14, 0.64), (19, 0.33)):
            pair = slice(c, c + 2)
            diff = z[:, pair] - ref[:, pair]
            z[:, pair] = ref[:, pair] + (0.66 * diff + 0.34 * frac * shift[:, h]).clamp(
                -9.0, 9.0
            )
        states.append(z)
        wet.append(wl)
        sat.append(sl)
    return Column(torch.stack(states, 1), torch.stack(wet, 1), torch.stack(sat, 1))
