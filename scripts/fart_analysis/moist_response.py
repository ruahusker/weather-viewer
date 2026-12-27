"""Learn how to condition FART's fixed reflectivity generator.

A bounded change in the probability of rain keeps conditional intensity fixed.
The two fits use identical spatial networks with and without moist dynamics.
Only the small conditioning network receives gradients. Neither forecast
noise, generated frames nor observations are inputs to this network.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis import moist_learn

LIMIT = 0.80
FITTED = ("columns", "moist")
HORIZON = (15, 21)


def scale(h: np.ndarray) -> np.ndarray:
    z = np.clip((h.astype("f") - HORIZON[0]) / (HORIZON[1] - HORIZON[0]), 0, 1)
    return z * z * (3 - 2 * z)


def layers() -> nn.Sequential:
    net = nn.Sequential(
        nn.Conv2d(moist_learn.N_FULL, 16, 1),
        nn.SiLU(),
        nn.Conv2d(16, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
        nn.Tanh(),
    )
    nn.init.zeros_(net[-2].weight)
    nn.init.zeros_(net[-2].bias)
    return net


def adjust(x: np.ndarray, gain: np.ndarray) -> np.ndarray:
    # Keep the rain rate divided by its effective wet probability. This
    # is the intensity used by FART's smooth reflectivity prior.
    if (
        x.shape[:-1] != gain.shape
        or not np.isfinite(gain).all()
        or abs(gain).max() > 1.0001
    ):
        raise ValueError("Invalid response")
    y = x.astype("f", copy=True)
    pop = y[..., 0].copy()
    y[..., 0] = np.clip(pop + LIMIT * gain * pop * (1 - pop), 0.0, 1.0)
    y[..., 1] *= np.maximum(0.12, y[..., 0]) / np.maximum(0.12, pop)
    return y


def optical_weights() -> np.ndarray:
    offset = 128 // 2 % 5
    pos = np.clip((np.arange(128, dtype="f") - offset) / 5, 0, 24)
    # OpenCV remap quantizes linear coordinates to 1/32.
    v = np.rint(pos * 32) / 32
    return np.maximum(0, 1 - abs(v[:, None] - np.arange(25, dtype="f")))


def spread(z: torch.Tensor, w: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    a = torch.cat((z * mask, mask), 1)
    m = w @ a @ w.T
    return m[:, :1] / m[:, 1:].clamp_min(1e-6)


def torch_channels(raw: torch.Tensor, gain: torch.Tensor) -> tuple:
    """Mirror the production prior and OpenCV channels for gradient fitting."""
    pop, rate, th, t, d, u, v, low, mid, shear, rh, omega = raw[:, :12].split(1, dim=1)
    pred = (pop + LIMIT * gain * pop * (1 - pop)).clamp(0, 1)
    rain = (rate * pred.clamp_min(0.12) / pop.clamp_min(0.12)).clamp(0, 8.0)
    intensity = (25.4 * rain / pred.clamp_min(0.12)).clamp_min(0.001)
    z = (10 * torch.log10((200 * intensity.pow(1.6)).clamp_min(1))).clamp(0, 52)
    dbz = (
        ((pred - 0.08) / 0.42).clamp(0, 1) * z + th * 10 * (pred + 0.15).clamp(0, 1)
    ).clamp(0, 58)
    prior = torch.where(dbz >= gen.MIN_DBZ, dbz / gen.DBZ_SCALE, 0.0)
    avg = F.avg_pool2d(F.pad(prior, (5,) * 4, mode="replicate"), 11, 1)
    peak = F.max_pool2d(prior, 11, 1, 5)
    a = F.pad(prior, (1,) * 4, mode="reflect")
    gx = (
        a[:, :, :-2, 2:]
        + 2 * a[:, :, 1:-1, 2:]
        + a[:, :, 2:, 2:]
        - a[:, :, :-2, :-2]
        - 2 * a[:, :, 1:-1, :-2]
        - a[:, :, 2:, :-2]
    )
    gy = (
        a[:, :, 2:, :-2]
        + 2 * a[:, :, 2:, 1:-1]
        + a[:, :, 2:, 2:]
        - a[:, :, :-2, :-2]
        - 2 * a[:, :, :-2, 1:-1]
        - a[:, :, :-2, 2:]
    )
    norm = torch.sqrt((gx.square() + gy.square()).clamp_min(1.0e-16)).clamp_max(2.0)
    log_rate = torch.log1p(10 * rain) / 3
    cond = torch.cat(
        [
            prior,
            avg,
            peak,
            norm,
            pred,
            log_rate,
            th.clamp(0, 1),
            ((t - 55) / 30).clamp(-3.5, 3.5),
            ((t - d) / 20).clamp(0, 2),
            (u / 25).clamp(-3, 3),
            (v / 25).clamp(-3, 3),
            ((low - mid - 22) / 10).clamp(-3.5, 3.5),
            (shear / 40).clamp(0, 3.5),
            torch.zeros_like(th),
        ],
        1,
    )
    # Out-of-place version to preserve the gradient through coverage.
    floor = 0.028 + 0.012 * ((0.14 - pred) / 0.05).clamp(0, 1)
    weight = torch.maximum(
        (pred - 0.14) / 0.08,
        torch.maximum(
            (log_rate - floor) / (0.052 - floor), (prior * gen.DBZ_SCALE - 6) / 8
        ),
    ).clamp(0, 1)
    adjust = 0.1 * ((torch.nan_to_num(rh, nan=60.0) - 60.0) / 30.0).clamp(
        -1.0, 1.0
    ) - 0.1 * (torch.nan_to_num(omega) / 0.4).clamp(-1.0, 1.0)
    frac = weight + adjust * (4 * weight * (1 - weight))
    return cond, frac.square() * (3 - 2 * frac)


def loss(
    z: torch.Tensor, gain: torch.Tensor, radar: torch.Tensor, base: torch.Tensor
) -> torch.Tensor:
    """Marginal utility relative to r29, including clearing on matched scans.

    Pixels outside usable radar coverage contribute no target. Training
    batches contain consecutive triples in the original order. Reward hits
    supported by nearby returns, charge for false coverage and lingering,
    and limit deviations around established peaks.
    """
    ok = (radar > -80).float()
    obs = (radar >= 20).float()
    wet = (base >= 20).float()
    # A small temperature in the logistic loss gives the 20 dBZ boundary
    # a useful gradient. Verification uses the actual hard thresholds.
    new = torch.sigmoid((z - 20) / 2.2)
    old = torch.sigmoid((base - 20) / 2.2)
    den = F.avg_pool2d(ok, 11, 1, 5)
    near = F.avg_pool2d(obs, 11, 1, 5) / den.clamp_min(0.1)
    change = new - old
    utility = 0.58 * obs + 0.42 * near - 0.19
    value = change * utility
    strong = torch.sigmoid((z - 35) / 2.8) - torch.sigmoid((base - 35) / 2.8)
    value = value + 0.25 * strong * ((radar >= 35).float() - 0.055)
    # Charge for changing well established storm centers. Penalize
    # indiscriminate broadening or contraction of the wet area.
    costs = (
        0.014 * gain.square()
        + 0.040 * change.square()
        + 0.001 * (base >= 35).float() * (z - base).abs()
    )
    norm = ok.sum().clamp_min(1)
    delta = (ok * change).sum() / norm
    error = ((costs - value) * ok).sum() / norm + 2.0 * delta.square()

    def seq(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, 3, 128, 128)

    starts = seq(wet * obs * ok)
    moves = seq(change) * seq(ok) * (0.52 - seq(obs))
    # Include both one- and two-hour retention and exit at a fixed place.
    penalty = (starts[:, :2] * moves[:, 1:]).sum() + 0.5 * (
        starts[:, 0] * moves[:, 2]
    ).sum()
    return 1000 * (error + 0.24 * penalty / norm)


def check_inputs(v: np.ndarray) -> None:
    if (
        v.ndim != 4
        or v.shape[1:] != (128, 128, 14)
        or np.any(v[..., 0] < 0)
        or np.any(v[..., 0] > 1)
        or np.any(v[..., 1] < 0)
    ):
        raise ValueError("Invalid pre-echo precipitation")
    if not np.isfinite(v[..., :10]).all():
        raise ValueError("Missing original generator weather")
