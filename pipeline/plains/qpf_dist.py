"""Binned/quantile ordinal QPF distribution network replacing P(wet) * E[amount|wet].

Operates on FART's exact observation-only 87-feature + 5-prior schema from
hydro/cases.npy. Predicts monotonic exceedance probabilities across 8 hourly
liquid-equivalent thresholds [0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.50, 0.75]
in/hr, plus a heavy-tail continuous conditional rate head and calibrated
non-smearing deterministic reconstruction.

Observation-only: no HRRR or NWP products enter features, labels, or calibration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

VERSION = 1
THRESHOLDS = np.array([0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.50, 0.75], dtype=np.float32)
N_THR = len(THRESHOLDS)
N_CLASSES = N_THR + 1  # 0=dry (<0.01"), 1..8 = hourly amount bins
DEFAULT_FEATURES = 87
DEFAULT_PRIORS = 5


class QPFDistNet(nn.Module):
    """Ordinal/categorical hourly QPF distribution specialist with residual prior skip."""

    def __init__(
        self,
        in_features: int = DEFAULT_FEATURES,
        n_priors: int = DEFAULT_PRIORS,
        width: int = 192,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_priors = n_priors
        self.width = width
        self.dropout = dropout
        self.register_buffer("center", torch.zeros(in_features))
        self.register_buffer("scale", torch.ones(in_features))
        self.stem = nn.Sequential(
            nn.Linear(in_features + n_priors, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.block2 = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.SiLU()
        # Categorical logits over dry + 8 hourly precipitation bins -> monotonic exceedance via reverse cumsum.
        self.bin_head = nn.Linear(width, N_CLASSES)
        # Separate conditional heavy-tail rate (in/hr) when precipitation >= 0.01".
        self.rate_head = nn.Linear(width, 1)
        # Warm-start dry class high (~95% dry hours).
        with torch.no_grad():
            bias = torch.linspace(-1.0, -5.5, N_CLASSES)
            bias[0] = 3.0
            self.bin_head.bias.copy_(bias)
            self.rate_head.bias.fill_(-2.5)

    def forward(self, x: Tensor, prior: Tensor) -> tuple[Tensor, Tensor]:
        xn = ((x - self.center) * self.scale).clamp(-6.0, 6.0)
        # Transform prior probabilities safely.
        p = prior.clamp(0.0, 10.0)
        h = self.stem(torch.cat((xn, p), dim=-1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        logits = self.bin_head(h)
        # Positive conditional expected intensity for heavy-tail upper bin.
        cond_rate = 0.01 + F.softplus(self.rate_head(h)).squeeze(-1)
        return logits, cond_rate


def exceedance_probs(logits: Tensor) -> Tensor:
    """Strictly decreasing exceedance probabilities P(R >= thr_k) shape (B, N_THR)."""
    p = logits.softmax(dim=-1)[:, 1:]
    return p.flip(-1).cumsum(-1).flip(-1)


def qpf_dist_loss(
    logits: Tensor,
    cond_rate: Tensor,
    wet_obs: Tensor,
    amt_obs: Tensor,
) -> Tensor:
    """Joint multi-threshold ordinal BCE + weighted CE + heavy-tail Gamma loss.

    wet_obs: (B,) float {0, 1} or NaN
    amt_obs: (B,) float hourly liquid amount (in) or NaN (valid when wet_obs finite)
    """
    valid = torch.isfinite(wet_obs) & torch.isfinite(amt_obs)
    if not valid.any():
        return logits.sum() * 0.0
    logits_v = logits[valid]
    rate_v = cond_rate[valid]
    amt_v = amt_obs[valid].clamp(0.0, 8.0)
    wet_v = wet_obs[valid] > 0.5

    # Exact amount-derived class index (0 = <0.01", 1..8 = THRESHOLDS bins).
    edges = torch.tensor(THRESHOLDS, device=logits.device, dtype=amt_v.dtype)
    cls_idx = (amt_v.unsqueeze(-1) >= edges).sum(dim=-1).long().clamp(0, N_CLASSES - 1)
    # Upweight moderate/heavy precipitation bins so model stays sharp on >=0.10" and >=0.50".
    cls_w = 1.0 + 0.5 * cls_idx.float()
    ce = F.cross_entropy(logits_v, cls_idx, reduction="none")
    ce_loss = (ce * cls_w).sum() / cls_w.sum().clamp_min(1.0)

    # Monotonic exceedance BCE weighted toward decision thresholds.
    p_exc = exceedance_probs(logits_v).clamp(1.0e-6, 1.0 - 1.0e-6)
    y_exc = (amt_v.unsqueeze(-1) >= edges).float()
    # [0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.50, 0.75]
    tw = torch.tensor([2.5, 1.5, 1.5, 3.0, 2.5, 2.5, 3.5, 2.5], device=logits.device)
    bce = F.binary_cross_entropy(p_exc, y_exc, reduction="none")
    bce_loss = (bce.mean(dim=0) * tw).sum() / tw.sum()

    # Conditional heavy-tail Gamma deviance on observed wet hours.
    if wet_v.sum() >= 4:
        r_obs = amt_v[wet_v].clamp(0.01, 6.0)
        r_hat = rate_v[wet_v].clamp(0.01, 6.0)
        ratio = r_obs / r_hat
        gamma_loss = (ratio - ratio.log() - 1.0).mean()
    else:
        gamma_loss = logits.new_tensor(0.0)
    return 0.8 * ce_loss + 2.2 * bce_loss + 0.20 * gamma_loss


def reconstruct_amount(
    p_exc: np.ndarray,
    cond_rate: np.ndarray,
    wet_cutoff: np.ndarray | float = 0.25,
    scale_factor: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Reconstruct non-smeared deterministic hourly QPF (in) from exceedance probs.

    When P(wet) < wet_cutoff, outputs exact 0.0 (eliminates widespread trace
    drizzle smearing). When active, integrates bin midpoints from the exceedance
    curve and blends with the conditional heavy-tail rate head.
    """
    # Expected value from the discrete exceedance distribution.
    p = np.clip(p_exc, 0.0, 1.0)
    # Bin widths for piecewise expectation: sum_k (thr_{k} - thr_{k-1}) * P(R >= thr_k)
    widths = np.diff(np.concatenate(([0.0], THRESHOLDS)))
    e_disc = (p * widths).sum(axis=-1)
    # Upper-tail contribution above 0.75"
    e_tail = p[:, -1] * np.maximum(0.0, cond_rate - float(THRESHOLDS[-1]))
    raw = (e_disc + e_tail) * scale_factor
    active = p[:, 0] >= wet_cutoff
    # Preserve mass inside active wet regions; suppress sub-cutoff drizzle noise.
    return np.where(active, np.maximum(raw, 0.01), 0.0).astype(np.float32)


def reconstruct_amount_v2(
    p_exc: np.ndarray,
    cond_rate: np.ndarray,
    soft_lo: float = 0.04,
    soft_hi: float = 0.20,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Zero-floor survival-function QPF expectation with a smooth Hermite wet gate.

    Unlike reconstruct_amount(), this function applies NO 0.01 in/hr floor to
    active hours, so lowering the threshold smoothly preserves light rain and
    snow (0.1"-1.0") without adding dry-sky drizzle mass.
    """
    p = np.clip(p_exc, 0.0, 1.0)
    widths = np.diff(np.concatenate(([0.0], THRESHOLDS)))
    e_disc = (p * widths).sum(axis=-1)
    e_tail = p[:, -1] * np.maximum(0.0, cond_rate - float(THRESHOLDS[-1]))
    raw = (e_disc + e_tail) * float(scale_factor)
    p_wet = p[:, 0]
    if soft_hi <= soft_lo:
        gate = (p_wet >= soft_lo).astype(np.float32)
    else:
        t = np.clip((p_wet - float(soft_lo)) / float(soft_hi - soft_lo), 0.0, 1.0)
        gate = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return (raw * gate).astype(np.float32)


def save_checkpoint(model: QPFDistNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": VERSION,
            "in_features": model.in_features,
            "n_priors": model.n_priors,
            "width": model.width,
            "dropout": model.dropout,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[QPFDistNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION:
        raise ValueError("Incompatible QPFDistNet checkpoint")
    model = QPFDistNet(obj["in_features"], obj["n_priors"], obj["width"], obj["dropout"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]
