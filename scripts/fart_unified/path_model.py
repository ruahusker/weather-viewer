"""Estimate whether earlier forecast echoes represented a real storm.

The paired forecast states and wind-relative histories are legitimate inputs.
Earlier radar labels supervise the hidden histories in the latent arm only.
Both arms marginalize all four possible past radar paths at inference.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import lagged, transport
from scripts.fart_unified import region_model as region
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net

ARMS = ("path", "latent")
N = 4
MISSING = 4
BRANCHES = 2 * N
INPUT = src.CHANNELS + BRANCHES
COUNTS = BRANCHES * (N + 1) * 2
WIDTH = net.WIDTH
AUX = BRANCHES * N
WEIGHT = 0.375


def states(z: np.ndarray) -> np.ndarray:
    """00, 01, 10, 11 in chronological order. Transport returns recent first."""
    if z.dtype != np.uint8 or z.ndim != 4 or z.shape[1:] != (2, 128, 128):
        raise ValueError("Require two native histories per sample")
    recent, old = z[:, 0], z[:, 1]
    code = (old >= 80).astype("u1") * 2 + (recent >= 80)
    code[(recent == lagged.UNKNOWN) | (old == lagged.UNKNOWN)] = MISSING
    return code


def inputs(frame: src.Frame, past: tuple) -> np.ndarray:
    """Append fractions of 3 km forecast pairs, retaining the missing mass."""
    x = frame.inputs(past)
    rows = []
    for history in past:
        fd = states(history)
        rows.extend(transport.pool(fd == i) for i in range(N))
    rates = np.stack(rows, -1).astype("f2") / 16
    return np.concatenate((x, rates), -1)


def counts(y: np.ndarray, past: tuple, measured: tuple) -> np.ndarray:
    """Joint frequencies in 4x4 blocks, ordered flow, forecast, radar, endpoint."""
    if (
        y.dtype != np.uint8
        or y.ndim != 3
        or y.shape[1:] != (128, 128)
        or np.any(y > 2)
        or len(past) != 2
        or len(measured) != 2
        or any(len(v) != len(y) for v in (*past, *measured))
    ):
        raise ValueError("Unpaired terminal and historical states")
    block = (
        np.arange(len(y) * 32 * 32, dtype="i4")
        .reshape(-1, 32, 32)
        .repeat(4, axis=1)
        .repeat(4, axis=2)
    )
    per = COUNTS // 2
    size = len(y) * 32 * 32 * per
    output = []
    for a, b in zip(past, measured, strict=True):
        f, h = states(a), states(b)
        ok = (f < MISSING) & (y > 0)
        ids = block * per + 2 * ((N + 1) * f + h) + (y == 2)
        bins = np.bincount(ids[ok], minlength=size).reshape(-1, 32, 32, per)
        output.append(bins.astype("u1"))
    return np.concatenate(output, -1)


def mixture(raw: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Form P(wet | weather, forecast history) using predicted histories only."""
    if raw.shape != (len(prior), 1 + 2 * AUX, 32, 32) or prior.shape[1:] != (1, 32, 32):
        raise ValueError("Expected paired paths")
    marginal = prior + 2 * torch.tanh(raw[:, :1] * 0.5)
    shape = (len(raw), BRANCHES, N, 1024)
    log_w = F.log_softmax(raw[:, 1 : 1 + AUX].reshape(shape), dim=2)
    logits = marginal + 4 * torch.tanh(raw[:, 1 + AUX :] * 0.25)
    p = (log_w.exp() * logits.sigmoid().reshape(shape)).sum(2)
    p = p.clamp(1e-7, 1 - 1e-7)
    mixed = (p.log() - torch.log1p(-p)).reshape(len(raw), BRANCHES, 32, 32)
    return torch.cat((marginal, mixed, log_w.reshape(len(raw), AUX, 32, 32), logits), 1)


class Path(nn.Module):
    """Identical parameterization for direct and hidden-history supervision."""

    def __init__(self, arm: str) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown paired path arm")
        self.arm = arm
        self.lead = nn.Linear(len(net.LEADS), net.CODE, bias=False)
        self.project = nn.Conv2d(INPUT, WIDTH, 1)
        self.merge = nn.Conv2d(WIDTH + net.CODE, WIDTH, 1)
        self.layers = nn.ModuleList(
            nn.Conv2d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in (1, 2, 1)
        )
        self.output = nn.Conv2d(WIDTH, 1 + 2 * AUX, 1)
        self.drop = nn.Dropout2d(0.05)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if x.shape != (len(h), INPUT, 32, 32) or h.shape != (len(x), len(net.LEADS)):
            raise ValueError("Weather and lead code do not match")
        z = F.silu(self.project(x))
        clock = self.lead(h)[:, :, None, None].expand(-1, -1, 32, 32)
        z = z + F.silu(self.merge(torch.cat((z, clock), 1)))
        for conv in self.layers:
            z = z + self.drop(F.silu(conv(z)))
        return mixture(self.output(z), region.odds(x[:, 1:2]))


def expected(z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Marginal for any unknown prior, otherwise take the matching forecast branch."""
    if x.shape[1] != INPUT or z.shape[1] < net.PREDICT:
        raise ValueError("Paired predictions and inputs required")
    p = z[:, : net.PREDICT].sigmoid()
    a = p[:, :1]
    return a[:, 0] + WEIGHT * ((p[:, 1:] - a) * x[:, -BRANCHES:]).sum(1)


def known(c: torch.Tensor) -> tuple:
    """Sum over previous radar states before computing direct supervision."""
    if c.shape[1:] != (COUNTS, 32, 32):
        raise ValueError("Expected 80 joint counts")
    view = c.reshape(len(c), BRANCHES, 2 * (N + 1), 1024)
    n = view[:, :, ::2] + view[:, :, 1::2]
    wet = view[:, :, 1::2]
    direct = torch.stack((n.sum(2), wet.sum(2)), 2).reshape(
        len(c), 2 * BRANCHES, 32, 32
    )
    return direct, n[:, :, :N], wet[:, :, :N]


def loss(
    z: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    c: torch.Tensor,
    arm: str,
    offset: int,
) -> torch.Tensor:
    if arm not in ARMS:
        raise ValueError("Unknown loss")
    valid, wet, n, b = region.compact(y)
    logits = z[:, 0]
    point = (n * F.softplus(logits) - b * logits).sum() / n.sum().clamp_min(1)
    p = expected(z, x)
    res = point + 0.012 * region.pair_loss(logits, n, b, offset)
    res = res + 0.009 * (
        region.window_loss(p, valid, wet, 11) + region.window_loss(p, valid, wet, 33)
    )
    direct, area, hit = known(c)
    res = res + 0.22 * net.conditional_loss(z[:, 1 : net.PREDICT], direct)
    if arm == "latent":
        i = net.PREDICT
        log_w = z[:, i : i + AUX].reshape(area.shape)
        conditional = z[:, i + AUX :].reshape(area.shape)
        # Cross-entropy of the measured history given the forecast pair,
        # balanced across forecast pairs. Conditional endpoint risk is
        # balanced across measured histories. Exclude all unknown histories.
        denom = area.sum((0, 2, 3)).clamp_min(4.0 * len(c))
        history = (-(area * log_w).sum((0, 2, 3)) / denom).mean()
        den = area.sum((0, 1, 3)).clamp_min(4.0 * len(c))
        risk = (
            (area * F.softplus(conditional) - hit * conditional).sum((0, 1, 3)) / den
        ).mean()
        res = res + 0.10 * history + 0.14 * risk
    return res


def stats(
    z: torch.Tensor, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    valid, wet, n, b = region.compact(y)
    p = expected(z, x)
    point = torch.stack(
        [a.sum((1, 2)) for a in (n, b, n * p, n * p.square() + (1 - 2 * p) * b)], 1
    )
    direct, _, _ = known(c)
    moments = net.integrals(z[:, 1 : net.PREDICT], direct)
    return torch.cat(
        (
            point,
            region.sums(p, valid, wet, 11),
            region.sums(p, valid, wet, 33),
            *moments,
        ),
        1,
    )
