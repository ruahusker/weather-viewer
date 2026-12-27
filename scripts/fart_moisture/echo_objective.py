"""Optimize map placement and changes against paired, observed radar in 2025."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Objective:
    placement: float
    pixel: float
    precision: float
    changes: float
    separation: float
    loss5: float
    amount: float
    bias: float

    def __post_init__(self) -> None:
        if not all(0 <= v <= 3 for v in vars(self).values()) or self.bias <= 0.0:
            raise ValueError("Invalid training objective")


VARIANTS = {
    "coverage": Objective(1.0, 0.52, 0.13, 0.0, 0.0, 0.12, 0.15, 0.85),
    "lifetime": Objective(0.83, 0.83, 0.30, 0.42, 0.13, 0.13, 0.22, 0.77),
    "focused": Objective(0.73, 1.0, 0.59, 0.32, 0.16, 0.15, 0.24, 0.65),
    "timing": Objective(0.8, 0.52, 0.36, 0.76, 0.29, 0.11, 0.18, 0.77),
}


def neighborhood(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Soft 33 km fractions skill over common coverage with 15 km stride."""
    if a.ndim != 4 or a.shape != b.shape or a.shape != mask.shape:
        raise ValueError("Expected NCHW with paired masks")
    z = F.avg_pool2d(
        torch.cat((a * mask, b * mask, mask), 1), 11, 5, 5, count_include_pad=True
    )
    x, y, count = z.chunk(3, dim=1)
    weight = (count >= 0.65).to(a.dtype) / count.clamp_min(0.65).square()
    return (2.0 * x * y * weight).sum() / (
        (x.square() + y.square()) * weight
    ).sum().clamp_min(1.0)


def overlap(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    y = (mask * b).sum()
    n = (mask * a).sum()
    h = (mask * a * b).sum()
    return h / (y + n - h).clamp_min(1.0), h / n.clamp_min(1.0), n / y.clamp_min(128.0)


def shifts(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    event = torch.stack(((1.0 - a) * b, a * (1.0 - b)), 1)
    common = torch.stack((a * b, (1.0 - a) * (1.0 - b)), 1)
    return event, common


def dynamics(
    pred: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if pred.shape[1] != 2 or pred.shape != truth.shape or pred.shape != mask.shape:
        raise ValueError("A pair is required for timing")
    joint = mask[:, 0] * mask[:, 1]
    predicted, _ = shifts(pred[:, 0], pred[:, 1])
    changed, unchanged = shifts(truth[:, 0], truth[:, 1])
    earlier = pred[:, 0]
    event_mask = torch.stack((joint, joint), 1)
    moving = neighborhood(predicted, changed, event_mask)
    # Hold the earlier state fixed during this term to avoid learning to
    # suppress initial hits in order to reduce later apparent false alarms.
    wet0 = earlier.detach() * joint
    dry0 = (1.0 - earlier.detach()) * joint
    wet1 = pred[:, 1]

    def share(a: torch.Tensor) -> torch.Tensor:
        return (a * wet1).sum() / a.sum().clamp_min(64.0)

    difference = share(wet0 * unchanged[:, 0]) - share(wet0 * changed[:, 1])
    contrast = share(dry0 * changed[:, 0]) - share(dry0 * unchanged[:, 1])
    return moving, difference + 0.6 * contrast


def score(
    dbz: torch.Tensor, labels: torch.Tensor, tau: float, method: Objective
) -> tuple[torch.Tensor, torch.Tensor]:
    if labels.shape != dbz.shape or len(dbz) % 2 or dbz.ndim != 3 or tau <= 0:
        raise ValueError("Expected paired maps and a positive transition scale")
    h, w = dbz.shape[-2:]
    y = labels.reshape(-1, 2, h, w)
    mask = (y >= 0).to(dbz.dtype)
    target = (y >= 2).to(dbz.dtype)
    values = dbz.reshape_as(mask)
    pred = torch.sigmoid((values - 20.0) / tau)
    place = neighborhood(pred, target, mask)
    csi, prec, area = overlap(pred, target, mask)
    if method.loss5:
        light = neighborhood(
            torch.sigmoid((values - 5.0) / tau), (y >= 1).to(dbz.dtype), mask
        )
    else:
        light = place * 0.0
    if method.changes or method.separation:
        movement, contrast = dynamics(pred, target, mask)
    else:
        movement, contrast = place * 0.0, place * 0.0
    # A log penalty protects the first few batches from a weather episode
    # with much more or much less rain than its forecast.
    ratio = torch.log((area + 0.25) / (method.bias + 0.25))
    cost = F.smooth_l1_loss(ratio, torch.zeros_like(ratio), beta=0.4)
    gain = (
        method.placement * place
        + method.pixel * csi
        + method.precision * prec
        + method.changes * movement
        + method.separation * contrast
        + method.loss5 * light
        - method.amount * cost
    )
    return -gain, torch.stack(
        (place, csi, prec, area, light, movement, contrast)
    ).detach()
