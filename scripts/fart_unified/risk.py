"""Estimate rain probability conditioned on a proposed change to the FART map.

The two map rasters are forecast inputs computed without verification. The
weighted probability objective emphasizes existing rain and disagreements.
Its weights do not depend on whether a candidate wins.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import features, forecast, network

SOURCES = ("maps", "weather")
SEEDS = (41267, 41269, 41281)
WX = (
    "pop",
    "rate",
    "thunder",
    "p20",
    "p35",
    "dew",
    "depression",
    "rh850",
    "rh700",
    "rh500",
    "omega700",
    "shear",
    "unstable",
    "valid",
    "change_pop",
    "change_rate",
    "change_dew",
    "change_rh700",
    "change_omega700",
    "lead",
    "local_sin",
    "local_cos",
    "year_sin",
    "year_cos",
)
STATIONS = (
    "depression",
    "fall_3h",
    "wet",
    "thunder",
    "recent_rain",
    "cool_3h",
    "coverage",
)
CLOUD = (
    "window",
    "water_vapor",
    "cooling",
    "growth",
    "valid",
    "halfway_wv",
    "upstream_wv",
    "upstream_deep",
    "upstream_coverage",
)
COLUMNS = (
    *[features.WX.index(k) for k in WX],
    *[network.WX + features.SURF.index(k) for k in STATIONS],
    *[network.LAND + features.ABI.index(k) for k in CLOUD],
)
PROB = ("p20", "p5", "p35", "organized")
CHOICES = (
    "cover5",
    "cover15",
    "cover20",
    "cover25",
    "cover35",
    "mean_positive_dbz_scaled",
    "peak",
    "candidate5",
    "candidate20",
    "add",
    "drop",
    "brightening",
    "fading",
    "available",
)
CONTEXT = len(COLUMNS) + len(PROB)
TOTAL = CONTEXT + len(CHOICES)
GROUPS = ("all", "covered", "increase", "decrease")
WIDTH = 24
LIMIT = 1.45


def pool(values: np.ndarray) -> np.ndarray:
    n = len(values)
    if values.shape != (n, 128, 128):
        raise ValueError("Expected native 3 km tiles")
    return values.reshape(n, 32, 4, 32, 4).mean((2, 4), dtype="f")


def features_for(
    x: np.ndarray, p: np.ndarray, base: np.ndarray, fixed: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    n = len(x)
    if (
        base.shape != (n, 128, 128)
        or fixed.shape != base.shape
        or mask.shape != base.shape
        or mask.dtype != bool
        or x.shape != (n, 32, 32, network.TOTAL)
        or p.shape != (n, 32, 32, len(forecast.NAMES))
        or not np.isfinite(base).all()
        or not np.isfinite(fixed).all()
    ):
        raise ValueError("Features require forecast fields at matching coordinates")
    forecast.check(p)
    a = np.where(mask, base, 0)
    b = np.where(mask, fixed, 0)
    old = a >= 20
    new = b >= 20
    planes = [pool(a >= k) for k in (5, 15, 20, 25, 35)]
    planes.extend(
        [
            pool(np.maximum(a, 0) / 35),
            np.maximum(a.reshape(n, 32, 4, 32, 4).max((2, 4)), 0) / 35,
            pool(b >= 5),
            pool(new),
            pool(new & ~old),
            pool(old & ~new),
            pool(np.maximum(b.clip(0) - a.clip(0), 0) / 25),
            pool(np.maximum(a.clip(0) - b.clip(0), 0) / 25),
            pool(mask),
        ]
    )
    signal = np.stack(planes, axis=-1)
    v = np.concatenate(
        (p[..., [forecast.NAMES.index(k) for k in PROB]], x[..., COLUMNS], signal), -1
    )
    if v.shape != (n, 32, 32, TOTAL) or not np.isfinite(v).all():
        raise ValueError("Unstable risk features")
    return v.astype("f2")


def targets(y: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Wet and measured counts for all, existing, added and removed rain."""
    if b.shape != y.shape or b.shape != m.shape or np.isinf(y).any():
        raise ValueError("Unaligned observations")
    valid = np.isfinite(y)
    wet = (y >= 20) & valid
    old = b >= 20
    new = m >= 20
    counts = [
        pool(g & v) * 16
        for v in (wet, valid)
        for g in (valid, old, new & ~old, old & ~new)
    ]
    return np.stack(counts, axis=-1).astype("u1")


class Risk(nn.Module):
    def __init__(self, source: str) -> None:
        super().__init__()
        if source not in SOURCES:
            raise ValueError("Unknown inputs")
        self.source = source
        self.local = nn.Sequential(
            network.layer(TOTAL, WIDTH, 1), network.Residual(WIDTH)
        )
        self.wide = nn.Sequential(
            network.layer(WIDTH, WIDTH, 3), network.Residual(WIDTH)
        )
        self.correction = nn.Sequential(
            network.layer(WIDTH * 2, WIDTH, 1),
            nn.Dropout2d(0.12),
            nn.Conv2d(WIDTH, 1, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != TOTAL or x.size(2) % 4 or x.size(3) % 4:
            raise ValueError("Wrong risk input")
        base = x[:, :1].clamp(0.001, 0.999)
        maps = x[:, CONTEXT:]
        if self.source == "weather":
            maps = torch.zeros_like(maps)
        elif reverse:
            maps = torch.flip(maps, (2, 3))
        x = torch.cat((x[:, :CONTEXT], maps), 1)
        a = self.local(x)
        b = self.wide(F.avg_pool2d(a, 4, 4))
        c = F.interpolate(b, scale_factor=4, mode="bilinear", align_corners=False)
        delta = self.correction(torch.cat((a, c), 1)).tanh() * LIMIT
        return torch.sigmoid(torch.logit(base) + delta)


def importance(x: torch.Tensor) -> torch.Tensor:
    """Emphasize areas that would change, including nearby competing returns."""
    k = CONTEXT
    near = x[:, k + CHOICES.index("cover20") : k + CHOICES.index("cover20") + 1]
    i = k + CHOICES.index("add")
    edit = x[:, i : i + 2].sum(1, keepdim=True)
    context = F.avg_pool2d(edit, 3, 1, 1)
    return 1 + 3 * near + 12 * edit + 12 * context


def objective(p: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Use only measured coverage. Group-specific outcomes are for reporting."""
    w = importance(x)
    yes = y[:, :1]
    area = y[:, 4:5]
    loss = -(yes * p.log() + (area - yes) * torch.log1p(-p))
    return (loss * w).sum() / ((area * w).sum().clamp_min(1))


def errors(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sum Brier errors and exposure without treating missing scans as dry."""
    wet, seen = y.chunk(2, dim=1)
    se = wet * (1 - p).square() + (seen - wet) * p.square()
    return torch.stack((seen, wet, se), -1).sum((2, 3))


def selection(pred: np.ndarray, base: np.ndarray, lead: np.ndarray) -> dict:
    if (
        pred.shape != base.shape
        or pred.shape != (len(lead), 4, 3)
        or not np.array_equal(pred[..., :2], base[..., :2])
    ):
        raise ValueError("Scores do not match")
    values = {}
    total = 0.0
    for name, ix, importance_band in [
        ("early", lead < 36, 0.30),
        ("late", lead >= 36, 0.70),
    ]:
        obs, y, mse = pred[ix].sum(0, dtype="d").T
        std = base[ix, :, 2].sum(0, dtype="d")
        if not np.all((obs > 0) & (std > 0)):
            raise ValueError("Validation missing a decision class")
        delta = mse / std - 1
        total += importance_band * float(delta @ np.array([0.40, 0.20, 0.20, 0.20]))
        values[name] = {
            "count": obs.tolist(),
            "wet": y.tolist(),
            "brier": (mse / obs).tolist(),
            "relative": delta.tolist(),
        }
    return {"loss": total, **values}
