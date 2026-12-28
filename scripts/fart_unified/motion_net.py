"""Eight-state lifetime probabilities from three same-issue FART forecasts.

Code 0 means no 20 dBZ return at any hour. Code 5 means wet at t-2, clear
at t-1, wet at t. No verifying path or measured mask enters the predictor.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import detail_model, lagged
from scripts.fart_unified import motion_features as fields

WIDTH = 24
DILATIONS = (1, 2, 4)
LOCAL = 9
AUX = 0.25
# Residual logits over the dry reference. Start with rare joint rain.
BIAS = (-4.0, -4.4, -4.2, -4.0, -5.0, -4.2, -4.0)
LABELS = ("current", "after_wet1", "after_wet2", "after_clear", "revival", "continuing")
STRATA = ("all", "mobile", "hit1", "hit2", "clear", "gap", "unbroken")


def pixel(x: torch.Tensor) -> torch.Tensor:
    known = x != lagged.UNKNOWN
    z = torch.where(known, x, 0)
    return torch.cat(
        ((z / 160).clamp(max=1.5), (z >= 20).float(), (z >= 80).float()), 1
    )


def features(a: torch.Tensor, when: torch.Tensor, arm: str) -> torch.Tensor:
    if (
        arm not in fields.ARMS
        or a.ndim != 4
        or a.shape[1:] != (fields.TOTAL, 32, 32)
        or when.shape != (len(a), detail_model.CLOCK)
    ):
        raise ValueError("Mismatched clock or motion")
    j = {"still": 0, "wind": fields.LOCAL, "spread": fields.LOCAL + fields.MOVING}[arm]
    code = when[:, :, None, None].expand(-1, -1, 32, 32)
    return torch.cat((a[:, : fields.LOCAL], a[:, j : j + fields.MOVING], code), 1)


class Motion(nn.Module):
    """A native intensity term plus bilinearly expanded mesoscale logits."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in fields.ARMS:
            raise ValueError("Unregistered motion model")
        self.arm = arm
        self.start = nn.Conv2d(
            fields.LOCAL + fields.MOVING + detail_model.CLOCK, WIDTH, 1
        )
        self.layers = nn.ModuleList(
            nn.Conv2d(WIDTH, WIDTH, 3, dilation=d, padding=d) for d in DILATIONS
        )
        self.drop = nn.Dropout2d(0.08)
        self.area = nn.Conv2d(WIDTH, 7, 1)
        self.location = nn.Conv2d(LOCAL, 7, 1, bias=False)
        with torch.no_grad():
            self.area.weight.zero_()
            self.area.bias.copy_(torch.tensor(BIAS))
            self.location.weight.zero_()

    def forward(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        when: torch.Tensor,
        control: str | None = None,
    ) -> torch.Tensor:
        if (
            x.shape != (len(a), 3, 128, 128)
            or x.dtype != torch.float32
            or a.dtype != torch.float32
        ):
            raise ValueError("Need native and pooled windows")
        if control and self.training:
            raise ValueError("Only use controls with frozen weights")
        z = F.silu(self.start(features(a, when, control or self.arm)))
        for layer in self.layers:
            z = z + self.drop(F.silu(layer(z)))
        raw = F.interpolate(
            self.area(z), size=(128, 128), mode="bilinear", align_corners=False
        ) + self.location(pixel(x))
        return torch.cat((torch.zeros_like(raw[:, :1]), raw), 1).softmax(1)


def divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a / b.clamp(min=1.0e-8)


def probabilities(p: torch.Tensor) -> torch.Tensor:
    if p.ndim != 4 or p.shape[1] != 8:
        raise ValueError("Require probabilities for all eight three-hour paths")
    a, b, c, d, e, f, g, h = p.unbind(1)
    return torch.stack(
        [
            b + d + f + h,
            divide(d + h, c + d + g + h),
            divide(f + h, e + f + g + h),
            divide(b + f, a + b + e + f),
            divide(f, e + f),
            divide(h, g + h),
        ],
        1,
    )


def conditional(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Forecast-only conditional scores. Never assume observed presence here."""
    if x.shape != (len(p), 3, *p.shape[2:]):
        raise ValueError("Unmatched history")
    z = probabilities(p)
    first, second, _ = ((x >= 80) & (x != lagged.UNKNOWN)).unbind(1)
    # A separate sensitivity ranking, conditional on either earlier R29a call
    # having verified. Marginalize which is reliable if both were wet.
    return (z[:, 0] + first * z[:, 2] + second * z[:, 1]) / (
        1 + first.float() + second.float()
    )


def compatible(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sum joint probability over unknown radar states without inventing rain."""
    if p.ndim != 4 or p.shape[1] != 8 or y.shape != (len(p), 3, *p.shape[2:]):
        raise ValueError("Incompatible temporal labels")
    n, _, h, w = p.shape
    q = p.reshape(n, 2, 2, 2, h, w)
    for j in range(3):
        leg = y[:, j].reshape(n, *([1] * (2 - j)), h, w)
        clear, wet = q.unbind(1)
        q = torch.where(leg == 0, clear + wet, torch.where(leg == 2, wet, clear))
    return q


def masks(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Diagnostics. Observed status is never passed to Motion.forward."""
    if x.shape != y.shape or x.ndim != 4 or x.shape[1] != 3:
        raise ValueError("Three forecast and verification fields required")
    last = (y[:, 2] > 0) & (x[:, 2] != lagged.UNKNOWN)
    prior = (x >= 80) & (x != lagged.UNKNOWN) & (y == 2)
    ok1 = last & prior[:, 1]
    ok2 = last & prior[:, 0]
    return torch.stack(
        (
            last,
            last & (x[:, 2] >= 20) & (x[:, 2] < 140),
            ok1,
            ok2,
            last & (y[:, 1] == 1),
            ok2 & (y[:, 1] == 1),
            ok2 & (y[:, 1] == 2),
        ),
        1,
    )


def objective(p: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    obs = (y > 0).any(1)
    # Weights depend on the simulated forecast alone, never observed rain.
    weight = obs.float() * (1 + 2 * ((x >= 80) & (x != lagged.UNKNOWN)).any(1).float())
    nll = -torch.log(compatible(p, y).clamp(min=1e-7))
    joint = (weight * nll).sum() / weight.sum().clamp(min=1)
    pred = probabilities(p)[:, 1:3]
    eligible = masks(x, y)[:, 2:4]
    actual = y[:, 2:3] == 2
    cond = -torch.log(torch.where(actual, pred, 1 - pred).clamp(min=1e-7))
    # Discount exceptionally sparse mini-batches.
    aux = (cond * eligible).sum() / eligible.float().sum().clamp(min=256)
    return joint + AUX * aux


def statistics(p: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    z = probabilities(p)
    a = torch.cat([z[:, :1], z], 1)
    valid = masks(x, y).float()
    yes = (y[:, 2:3] == 2).float()
    return torch.stack([valid, valid * yes, valid * a, valid * (a - yes) ** 2], 1).sum(
        (-2, -1)
    )
