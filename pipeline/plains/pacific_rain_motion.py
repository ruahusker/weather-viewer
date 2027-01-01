"""Independent precipitation steering for a private Pacific echo experiment.

Learn the relative contributions of the forecast winds across the column.
Cloud parallax, new development and decay limit the precision of this
velocity. The learned correction is bounded and varies on scales larger
than individual echoes. No surface accumulation or precipitation
probability is used in the horizontal motion calculation.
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
from . import pacific_rainflow as rain
from . import pacific_spin as spin
from . import pacific_steering as steer
from . import pacific_transport as tr

VERSION = "r38-rain-motion-1"


class Motion(nn.Module):
    def __init__(self, width: int = 16, *, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        w = width
        self.encoder = nn.Sequential(
            pf.block(air.CHANNELS + 2 * len(rain.LAYERS), w),
            pf.block(w, w, 2),
            pf.block(w, w),
        )
        self.head = nn.Sequential(pf.block(w, w), nn.Conv2d(w, len(rain.PRIOR) + 2, 1))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.head[-1].weight)
        self.register_buffer("coeff", torch.from_numpy(steer.knots()))
        self.register_buffer(
            "prior", torch.tensor(rain.PRIOR).log()[None, :, None, None]
        )
        self.register_buffer("taper", torch.from_numpy(steer.halo()))

    def forward(self, x: Tensor, layers: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.shape[1:] != (6, air.CHANNELS, steer.CY, steer.CX) or layers.shape != (
            len(x),
            19,
            len(rain.PRIOR),
            2,
            steer.NY,
            steer.NX,
        ):
            raise ValueError("Wind and thermodynamic forecast do not agree")
        atmos = layers[
            :,
            3::3,
            :-1,
            :,
            steer.Y0 : steer.Y0 + steer.CY,
            steer.X0 : steer.X0 + steer.CX,
        ]
        a = torch.cat((x, atmos.flatten(2, 3) / 6), 2).flatten(0, 1)
        raw = self.head(self.encoder(a))
        raw = F.avg_pool2d(raw, 3, 1, 1, count_include_pad=False)
        raw = F.interpolate(raw, scale_factor=2, mode="bilinear", align_corners=False)
        raw = F.pad(raw, steer.PAD, mode="replicate") * self.taper
        extras = self.coeff @ raw.reshape(len(x), 6, -1)
        s = extras.reshape(len(x), 19, -1, steer.NY, steer.NX)
        weights = torch.softmax(self.prior + s[:, :, :-2], dim=2)
        adjustment = (
            1.8 * torch.tanh(s[:, :, -2:])
            if self.residual
            else torch.zeros_like(s[:, :, -2:])
        )
        return (weights.unsqueeze(3) * layers).sum(2) + adjustment, weights, adjustment


def load(path: Path, device: str = "cpu") -> Motion:
    b = torch.load(path, map_location="cpu", weights_only=True)
    if (
        b["version"] != VERSION
        or b["layers"] != rain.VERSION
        or b["air"] != air.VERSION
    ):
        raise ValueError("Wrong rain steering release")
    m = Motion(b["width"], residual=b["residual"])
    m.load_state_dict(b["model"])
    if not all(torch.isfinite(v).all() for v in m.state_dict().values()):
        raise ValueError("Invalid motion weights")
    return m.eval().to(device)


def open_model(work: Path, name: str | None) -> Motion | None:
    if not name:
        return None
    if name == "prior":
        return Motion().eval()
    return load(work / name / "motion.pt")


@torch.inference_mode()
def velocity(
    net: Motion,
    context: np.ndarray,
    state: np.ndarray,
    cloud: np.ndarray,
    *,
    gradient: bool = False,
) -> np.ndarray:
    """Rain-bearing velocity in 12 km cells per hour."""
    if context.dtype != np.int8 or cloud.shape != (19, 2, tr.HEIGHT, tr.WIDTH):
        raise ValueError("Unexpected rain motion inputs")
    col = rain.pack(state).astype("f") / rain.QUANTUM
    winds = np.concatenate([col, pf.reduce(cloud, 2)[:, None]], axis=1)
    device = next(net.parameters()).device
    v, _, _ = net(
        torch.from_numpy(context[None]).to(device).float() / bands.SCALE,
        torch.from_numpy(winds[None]).to(device),
    )
    # The 24 km motion is smooth on the scale of a radar cell. Follow it
    # on the same 12 km trajectory mesh as the cloud and radar branches.
    u = (
        F.interpolate(v[0], scale_factor=2, mode="bilinear", align_corners=False)
        .cpu()
        .numpy()
    )
    if gradient:
        from . import pacific_gradient

        u = pacific_gradient.correct(state, u)
    return u


def displacement(u: np.ndarray, age: float) -> np.ndarray:
    """Trajectory from the original measurement, in 3 km pixels."""
    if not 0 <= age <= 0.2:
        raise ValueError("Unexpected measurement age")
    d = spin.transport(u)
    x, y = tr.grid()[:2]
    if age:
        start = spin.back(u[0] * age, 2)
        for p in d:
            p += tr.sample(start, x + p[0], y + p[1])
    return d * tr.STRIDE


def track(
    net: Motion,
    context: np.ndarray,
    state: np.ndarray,
    cloud: np.ndarray,
    age: float,
    *,
    gradient: bool = False,
) -> np.ndarray:
    """Rain-bearing trajectories from the measurement time, in 3 km pixels."""
    return displacement(velocity(net, context, state, cloud, gradient=gradient), age)
