"""Conditional initiation, persistence and clearing from prior FART echoes.

Every output is a Bernoulli logit at 20 dBZ. A wet prior selects survival
(and its complement, clearing). A dry prior selects onset. An unknown prior
uses the marginal estimate. Radar history used as a training label never
chooses a branch for the issued product.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import region_model as region
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transport

LEADS = (4, 7, 10, 12, 15, 18, 24, 36, 48, 60)
SEEDS = (63709, 63719, 63727)
WIDTH = 24
CODE = 8
# First is unconditional. Next four condition on static forecasts, four on
# advected forecasts, eight on earlier radar labels, and two on r29a hits.
POINT = 1
HISTORY = 8
PREDICT = POINT + HISTORY
TOTAL = PREDICT + HISTORY + 2
ARMS = {
    "weather": (),
    "static": (0,),
    "advect": (1,),
    "both": (0, 1),
    "shared": (0, 1),
    "observed": (0, 1),
}
RANGES = (("near", 4, 9), ("edge", 10, 12), ("early", 13, 35), ("late", 36, 60))


def weights(h: np.ndarray) -> np.ndarray:
    """Piecewise-linear learned lead code. No calendar or station identifier."""
    if (
        h.ndim != 1
        or not np.issubdtype(h.dtype, np.integer)
        or np.any((h < 4) | (h > 60))
    ):
        raise ValueError("Supported forecast hours are F04–60")
    knots = np.array(LEADS)
    i = np.searchsorted(knots, h).clip(1, len(knots) - 1)
    t = ((h - knots[i - 1]) / (knots[i] - knots[i - 1])).astype("f")[:, None]
    basis = np.eye(len(LEADS), dtype="f")
    return basis[i - 1] * (1 - t) + basis[i] * t


class Transition(nn.Module):
    """Shared weather response and two lag-specific wet and dry branches."""

    def __init__(self, arm: str) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown conditioning")
        self.arm = arm
        self.lead = nn.Linear(len(LEADS), CODE, bias=False)
        self.project = nn.Conv2d(src.CHANNELS, WIDTH, 1)
        self.merge = nn.Conv2d(WIDTH + CODE, WIDTH, 1)
        self.layers = nn.ModuleList(
            nn.Conv2d(WIDTH, WIDTH, 3, dilation=d, padding=d) for d in (1, 2, 1)
        )
        self.output = nn.Conv2d(WIDTH, TOTAL, 1)
        self.drop = nn.Dropout2d(0.05)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if (
            x.ndim != 4
            or x.shape[1:] != (src.CHANNELS, 32, 32)
            or h.shape != (len(x), len(LEADS))
        ):
            raise ValueError("Unaligned features and lead code")
        prior = region.odds(x[:, 1:2])
        clock = self.lead(h)
        if self.arm == "shared":
            clock = torch.zeros_like(clock)
        parts = [x[:, : src.CONTEXT]]
        for i in range(2):
            k = src.CONTEXT + i * src.PREVIOUS
            v = x[:, k : k + src.PREVIOUS]
            parts.append(v if i in ARMS[self.arm] else torch.zeros_like(v))
        z = F.silu(self.project(torch.cat(parts, 1)))
        z = z + F.silu(
            self.merge(
                torch.cat((z, clock[:, :, None, None].expand(-1, -1, 32, 32)), 1)
            )
        )
        for conv in self.layers:
            z = z + self.drop(F.silu(conv(z)))
        raw = self.output(z)
        # Allow larger shifts for survival than for the bulk wet frequency.
        main = prior + 2 * torch.tanh(raw[:, :1] * 0.5)
        return torch.cat((main, main + 4 * torch.tanh(raw[:, 1:] * 0.25)), 1)


def deployment(arm: str) -> tuple:
    """Combine lags geometrically in time with a fixed marginal fallback."""
    sources = ARMS[arm]
    if not sources:
        return ()
    return tuple(
        (i, j, 0.75 * w / len(sources))
        for i in sources
        for j, w in enumerate((2 / 3, 1 / 3))
    )


def expected(z: torch.Tensor, x: torch.Tensor, arm: str) -> torch.Tensor:
    """Average over predicted prior fractions only. Keep all unknown bins marginal."""
    p = z[:, :PREDICT].sigmoid()
    a = p[:, 0]
    out = a
    for mode, lag, weight in deployment(arm):
        i = src.CONTEXT + mode * src.PREVIOUS + lag * transport.N
        known = x[:, i]
        wet = x[:, i + transport.CHANNELS.index("wet")]
        k = 1 + 4 * mode + 2 * lag
        out = out + weight * known * (p[:, k] + wet * (p[:, k + 1] - p[:, k]) - a)
    return out


def forecast_counts(y: np.ndarray, history: tuple) -> np.ndarray:
    if len(history) != 2:
        raise ValueError("Need static and transported previous forecasts")
    return np.concatenate([transport.counts(y, a) for a in history], -1)


def radar_counts(y: np.ndarray, earlier: tuple, fixed: np.ndarray) -> np.ndarray:
    """Condition on the actual previous state and, separately, on prior r29a hits."""
    measured = forecast_counts(y, earlier)
    if earlier[0].shape != fixed.shape or fixed.dtype != np.uint8:
        raise ValueError("Unmatched prior hit")
    both = (earlier[0] >= 80) & (earlier[0] < 255) & (fixed >= 80) & (fixed < 255)
    prior = np.where(both, 80, 255).astype("u1")
    w = transport.counts(y, prior)
    return np.concatenate((measured, w[..., [2, 3, 6, 7]]), -1)


def integrals(z: torch.Tensor, c: torch.Tensor) -> tuple:
    # (exposures, positives, log loss, Brier, forecast sum), per field.
    n = c[:, ::2]
    b = c[:, 1::2]
    if n.shape != z.shape or b.shape != z.shape:
        raise ValueError("Unaligned conditional targets")
    p = z.sigmoid()
    return tuple(
        a.sum((-1, -2))
        for a in (
            n,
            b,
            n * F.softplus(z) - b * z,
            n * p.square() + (1 - 2 * p) * b,
            n * p,
        )
    )


def conditional_loss(z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    n = c[:, ::2]
    b = c[:, 1::2]
    # Mean over the individual conditionals prevents the dry class from
    # overwhelming rare wet areas. Very small wet samples have a weight floor
    # in the denominator to avoid a single event driving a whole update.
    denom = n.sum((0, 2, 3)).clamp_min(4.0 * len(n))
    return ((n * F.softplus(z) - b * z).sum((0, 2, 3)) / denom).mean()


def loss(
    z: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    c: torch.Tensor,
    arm: str,
    offset: int,
) -> torch.Tensor:
    if arm not in ARMS or c.shape[1] != (
        2 * (TOTAL - 1) if arm == "observed" else 2 * HISTORY
    ):
        raise ValueError("Training conditions differ")
    valid, wet, n, b = region.compact(y)
    logits = z[:, 0]
    point = (n * F.softplus(logits) - b * logits).sum() / n.sum().clamp_min(1)
    p = expected(z, x, arm)
    res = point + 0.012 * region.pair_loss(logits, n, b, offset)
    res = res + 0.009 * (
        region.window_loss(p, valid, wet, 11) + region.window_loss(p, valid, wet, 33)
    )
    for i in ARMS[arm]:
        k = 4 * i
        res = res + 0.22 / len(ARMS[arm]) * conditional_loss(
            z[:, k + 1 : k + 5], c[:, 2 * k : 2 * k + 8]
        )
    if arm == "observed":
        res = res + 0.14 * conditional_loss(z[:, 9:17], c[:, 16:32])
        res = res + 0.035 * conditional_loss(z[:, 17:19], c[:, 32:36])
    return res


def stats(
    z: torch.Tensor, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, arm: str
) -> torch.Tensor:
    valid, wet, n, b = region.compact(y)
    p = expected(z, x, arm)
    point = torch.stack(
        [a.sum((1, 2)) for a in (n, b, n * p, n * p.square() + (1 - 2 * p) * b)], 1
    )
    moments = integrals(z[:, 1:PREDICT], c[:, : 2 * HISTORY])
    return torch.cat(
        (
            point,
            region.sums(p, valid, wet, 11),
            region.sums(p, valid, wet, 33),
            *moments,
        ),
        1,
    )


def selection(a: np.ndarray, h: np.ndarray, arm: str) -> dict:
    if a.shape != (len(h), 8 + 5 * HISTORY) or not np.isfinite(a).all():
        raise ValueError("Incomplete held-out scores")

    def scores(lo: int, hi: int) -> dict:
        row = a[(h >= lo) & (h <= hi)].astype("d").sum(0)
        n, b, f, r, c1, s1, c2, s2 = row[:8]
        if min(n, b, s1, s2) <= 0:
            raise ValueError("Empty selection window")
        areas, _, _, bs, _ = row[8:].reshape(5, HISTORY)
        bv = bs / areas.clip(min=1)
        cond = (
            np.stack([bv[i * 4 : i * 4 + 4] for i in ARMS[arm]]).mean(0)
            if ARMS[arm]
            else np.zeros(4)
        )
        score = r / n + 0.009 * (2 - c1 / s1 - c2 / s2) + 0.08 * cond.mean()
        return {
            "loss": float(score),
            "brier": float(r / n),
            "observed": float(b / n),
            "predicted": float(f / n),
            "soft33": float(c1 / s1),
            "soft99": float(c2 / s2),
            "conditional": cond.tolist(),
            "prior_wet_n": areas[1::2].tolist(),
        }

    d = {k: scores(lo, hi) for k, lo, hi in RANGES}
    d["loss"] = sum(
        d[k]["loss"] * w for k, w in zip(d, (0.12, 0.08, 0.25, 0.55), strict=True)
    )
    return d
