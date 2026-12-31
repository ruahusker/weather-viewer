"""3D `NeuralAtmos-v3`-fed hourly QPF distribution & pure-NumPy student (`qpf-na3-v2`).

Extends `QPFDistNet` (`87` station features + `5` priors) with the `14`
`NeuralAtmos-v3` 3D atmospheric physics channels (`ATMOS_PHYS_KEYS`: wet state,
wet probability, 700 hPa saturation p85/p90, 500 hPa vort adv, 250 hPa jet/div,
850/925 MFC, frontogenesis, bulk shear, 850-700 lapse, 10m div, orographic lift)
so precipitation intensity and probability respond directly to ocean/3D forcing.

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import Tensor, nn
from torch.nn import functional as F

from .qpf_dist import (
    DEFAULT_FEATURES,
    DEFAULT_PRIORS,
    N_CLASSES,
    THRESHOLDS,
    exceedance_probs,
    reconstruct_amount_v2,
)

VERSION = 2
STUDENT_VERSION = 3
NA3_PHYS_DIM = 14
QPF_NA3_FEATURES = DEFAULT_FEATURES + NA3_PHYS_DIM  # 101


class QPFNA3DistNet(nn.Module):
    """Residual LayerNorm+SiLU hourly QPF distribution teacher fed by `NeuralAtmos-v3`."""

    def __init__(
        self,
        in_features: int = QPF_NA3_FEATURES,
        n_priors: int = DEFAULT_PRIORS,
        width: int = 224,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.n_priors = int(n_priors)
        self.width = int(width)
        self.dropout = float(dropout)
        self.register_buffer("center", torch.zeros(self.in_features))
        self.register_buffer("scale", torch.ones(self.in_features))
        self.stem = nn.Sequential(
            nn.Linear(self.in_features + self.n_priors, self.width),
            nn.LayerNorm(self.width),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.LayerNorm(self.width),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.width, self.width),
            nn.LayerNorm(self.width),
        )
        self.block2 = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.LayerNorm(self.width),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.width, self.width),
            nn.LayerNorm(self.width),
        )
        self.act = nn.SiLU()
        self.bin_head = nn.Linear(self.width, N_CLASSES)
        self.rate_head = nn.Linear(self.width, 1)
        with torch.no_grad():
            bias = torch.linspace(-1.0, -5.5, N_CLASSES)
            bias[0] = 3.0
            self.bin_head.bias.copy_(bias)
            self.rate_head.bias.fill_(-2.5)

    def forward(self, x: Tensor, prior: Tensor) -> tuple[Tensor, Tensor]:
        xn = ((x - self.center) * self.scale).clamp(-6.0, 6.0)
        p = prior.clamp(0.0, 10.0)
        h = self.stem(torch.cat((xn, p), dim=-1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        logits = self.bin_head(h)
        cond_rate = 0.01 + F.softplus(self.rate_head(h)).squeeze(-1)
        return logits, cond_rate


class QPFNA3StudentNet(nn.Module):
    """Compact `101+5 -> 96 -> 56 -> 10` SiLU MLP matching `QPFNA3StudentNumPy` identically."""

    def __init__(
        self,
        in_features: int = QPF_NA3_FEATURES,
        n_priors: int = DEFAULT_PRIORS,
        h1: int = 96,
        h2: int = 56,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.n_priors = int(n_priors)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.register_buffer("center", torch.zeros(self.in_features))
        self.register_buffer("scale", torch.ones(self.in_features))
        self.fc1 = nn.Linear(self.in_features + self.n_priors, self.h1)
        self.fc2 = nn.Linear(self.h1, self.h2)
        self.fc3 = nn.Linear(self.h2, N_CLASSES + 1)

    def forward(self, x: Tensor, prior: Tensor) -> tuple[Tensor, Tensor]:
        xn = ((x - self.center) * self.scale).clamp(-6.0, 6.0)
        p = prior.clamp(0.0, 10.0)
        h = F.silu(self.fc1(torch.cat((xn, p), dim=-1)))
        h = F.silu(self.fc2(h))
        out = self.fc3(h)
        logits = out[:, :N_CLASSES]
        cond_rate = 0.01 + F.softplus(out[:, N_CLASSES])
        return logits, cond_rate


class QPFNA3StudentNumPy:
    """Zero-PyTorch pure-NumPy float32 inference (<1.0s/hr on 1-thread CPU)."""

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        self.center = np.ascontiguousarray(center, dtype=np.float32)
        self.scale = np.ascontiguousarray(scale, dtype=np.float32)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w3 = np.ascontiguousarray(w3, dtype=np.float32)
        self.b3 = np.ascontiguousarray(b3, dtype=np.float32)

    @classmethod
    def load(cls, path: Path) -> QPFNA3StudentNumPy:
        with np.load(path, allow_pickle=False) as d:
            if int(d["version"]) != STUDENT_VERSION:
                raise ValueError(f"Unsupported QPFNA3 student version: {int(d['version'])}")
            obj = cls(d["center"], d["scale"], d["w1"], d["b1"], d["w2"], d["b2"], d["w3"], d["b3"])
        for arr in (obj.center, obj.scale, obj.w1, obj.b1, obj.w2, obj.b2, obj.w3, obj.b3):
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite weights in QPFNA3StudentNumPy")
        return obj

    def predict_dist(
        self,
        x: np.ndarray,
        prior: np.ndarray,
        phys: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        p_exc = np.empty((n, len(THRESHOLDS)), dtype=np.float32)
        rate = np.empty(n, dtype=np.float32)
        in_f = len(self.center)
        n_p = prior.shape[1]
        if n == 0:
            return p_exc, rate
        split_f = x.shape[1] if phys is not None else in_f
        buf = np.empty((min(32768, n), in_f + n_p), dtype=np.float32)
        for i in range(0, n, 32768):
            j = min(i + 32768, n)
            xb = buf[: j - i]
            if phys is None:
                np.subtract(x[i:j], self.center, out=xb[:, :in_f], dtype=np.float32)
            else:
                xb[:, :split_f] = x[i:j]
                xb[:, split_f:in_f] = phys[i:j]
                np.nan_to_num(xb[:, :in_f], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                xb[:, :in_f] -= self.center
            xb[:, :in_f] *= self.scale
            np.clip(xb[:, :in_f], -6.0, 6.0, out=xb[:, :in_f])
            np.clip(prior[i:j], 0.0, 10.0, out=xb[:, in_f:])
            h = xb @ self.w1 + self.b1
            h *= expit(h)
            h = h @ self.w2 + self.b2
            h *= expit(h)
            out = h @ self.w3 + self.b3
            lg = out[:, :N_CLASSES]
            lg -= lg.max(axis=1, keepdims=True)
            probs = np.exp(lg)
            probs /= probs.sum(axis=1, keepdims=True)
            p_exc[i:j] = probs[:, 1:][:, ::-1].cumsum(axis=1)[:, ::-1]
            rate[i:j] = 0.01 + np.logaddexp(0.0, out[:, N_CLASSES])
        return p_exc, rate

    def predict(
        self,
        x: np.ndarray,
        prior: np.ndarray,
        *,
        soft_lo: float,
        soft_hi: float,
        scale_factor: float,
        phys: np.ndarray | None = None,
    ) -> np.ndarray:
        p_exc, rate = self.predict_dist(x, prior, phys=phys)
        out = reconstruct_amount_v2(
            p_exc, rate, soft_lo=soft_lo, soft_hi=soft_hi, scale_factor=scale_factor
        )
        return np.where(np.isfinite(out), np.clip(out, 0.0, 8.0), 0.0).astype(np.float32)


def save_checkpoint(model: QPFNA3DistNet, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[QPFNA3DistNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION:
        raise ValueError(f"Incompatible QPFNA3DistNet checkpoint version: {obj['version']}")
    model = QPFNA3DistNet(obj["in_features"], obj["n_priors"], obj["width"], obj["dropout"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


def save_student_npz(model: QPFNA3StudentNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez(
        tmp,
        version=np.int32(STUDENT_VERSION),
        in_features=np.int32(model.in_features),
        n_priors=np.int32(model.n_priors),
        center=model.center.detach().cpu().numpy().astype(np.float32),
        scale=model.scale.detach().cpu().numpy().astype(np.float32),
        w1=model.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
        b1=model.fc1.bias.detach().cpu().numpy().astype(np.float32),
        w2=model.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
        b2=model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        w3=model.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
        b3=model.fc3.bias.detach().cpu().numpy().astype(np.float32),
    )
    tmp.replace(path)


__all__ = [
    "NA3_PHYS_DIM",
    "QPFNA3DistNet",
    "QPFNA3StudentNet",
    "QPFNA3StudentNumPy",
    "QPF_NA3_FEATURES",
    "STUDENT_VERSION",
    "VERSION",
    "exceedance_probs",
    "load_checkpoint",
    "save_checkpoint",
    "save_student_npz",
]
