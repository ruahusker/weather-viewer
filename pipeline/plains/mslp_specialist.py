"""Warm-started 100% observation-only MSLP Specialist (`MSLPPlainsNet`).

Wraps `PhysicsPlainsNet` (`v3.5`, initialized from `v35_plains_phys_bf/member-*.pt`)
so step 0 matches `v3.5` bit-for-bit, then layers 4 strictly obs-only MSLP upgrades:
  1. Per-station float64 harmonic seasonal+diurnal MSLP normals (`mslp_normals.npy`,
     fit strictly on 2014-2024), replacing `PlainsNet`'s flat `1015 hPa` anchor.
  2. Per-station altimeter-to-MSLP temperature calibration (`alt_cal.npz`, lifting
     US pressure coverage from ~64% to ~95%) fed directly into a zero-init `MSLPHead`.
  3. Zero-init `NeuralQGAdapter` consuming frozen `NeuralQGCore` 3-hourly rollout
     trajectories (`state, delta-from-F00, 6h tendency`) interpolated to `F01..F60`.
  4. Optional Step B zero-init `ArcticUpstreamAdapter` (`use_arctic=True`) pooling
     105 Alaska/YT/NT/NU/QC surface stations + 25 Arctic RAOBs onto target stations.

All pressure internals match `observations.py` (`hPa - 1000.0`). Zero NWP,
reanalysis, or USCRN inputs are used anywhere.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .network import Batch, PlainsNet, difference, stencil
from .neural_qg import (
    NeuralQGAnalyzer,
    NeuralQGCore,
    NeuralQGGrid,
    STATE_CHANNELS,
    sample_sites,
)
from .physics_priors import PhysicsPlainsNet
from .records import LAGS, N_COEF, basis
from .training import build

MSLP_V1_VERSION = "plains-mslp-v1"
MSLP_V2_VERSION = "plains-mslp-v2"
ARCTIC_SURF_DIM = 18
ARCTIC_RAOB_DIM = 12
NQG_SCALE = np.array([10.0, 120.0, 80.0, 12.0, 12.0, 18.0, 18.0, 120.0], dtype=np.float32)
KNOT_LEADS = tuple(range(0, 61, 3))


def fit_mslp_normals(
    surf_mslp: np.ndarray,
    start_hour: int,
    coords: np.ndarray,
    *,
    ridge: float = 10.0,
    min_obs: int = 5000,
    fill_radius_km: float = 250.0,
) -> np.ndarray:
    """Fit smooth float64 harmonic seasonal+diurnal MSLP normals (N_s, 19) in hPa-1000."""
    n_h, n_s = surf_mslp.shape
    hours = np.arange(start_hour, start_hour + n_h, dtype=np.int64)
    xtx_reg = ridge * np.eye(N_COEF, dtype=np.float64)
    coefs = np.zeros((n_s, N_COEF), dtype=np.float64)
    counts = np.zeros(n_s, dtype=np.int64)
    xtx_all = np.zeros((n_s, N_COEF, N_COEF), dtype=np.float64)
    xty_all = np.zeros((n_s, N_COEF), dtype=np.float64)
    chunk = 4096
    for i in range(0, n_h, chunk):
        j = min(n_h, i + chunk)
        b = basis(hours[i:j]).astype(np.float64)
        y = surf_mslp[i:j].astype(np.float64)
        ok = np.isfinite(y) & (y >= -85.0) & (y <= 80.0)
        counts += ok.sum(axis=0)
        xty_all += np.where(ok, y, 0.0).T @ b
        for s0 in range(0, n_s, 128):
            s1 = min(n_s, s0 + 128)
            m = ok[:, s0:s1].astype(np.float64)
            xtx_all[s0:s1] += np.einsum("cs,ci,cj->sij", m, b, b, optimize=True)

    good = counts >= min_obs
    for s in range(n_s):
        if counts[s] >= 100:
            coefs[s] = np.linalg.solve(xtx_all[s] + xtx_reg, xty_all[s])

    if good.any() and (~good).any():
        d_xy = difference(coords[good], coords)
        d2 = (d_xy[..., 0] ** 2 + d_xy[..., 1] ** 2) / (fill_radius_km ** 2)
        w = np.exp(-0.5 * d2)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        filled = w @ coefs[good]
        alpha = np.clip(counts / float(min_obs), 0.0, 1.0)[:, None]
        coefs = np.where(good[:, None], coefs, alpha * coefs + (1.0 - alpha) * filled)
    return coefs.astype(np.float32)


def fit_alt_calibration(
    surf_mslp: np.ndarray,
    surf_alt: np.ndarray,
    surf_t_f: np.ndarray,
    *,
    min_obs: int = 500,
    ridge_a: float = 50.0,
    ridge_b: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-station `mslp - alt ≈ a_i + b_i * ((T_F - 55)/30)` strictly on training split."""
    n_h, n_s = surf_mslp.shape
    s_w = np.zeros(n_s, dtype=np.float64)
    s_t = np.zeros(n_s, dtype=np.float64)
    s_t2 = np.zeros(n_s, dtype=np.float64)
    s_d = np.zeros(n_s, dtype=np.float64)
    s_td = np.zeros(n_s, dtype=np.float64)
    for i in range(0, n_h, 8192):
        j = min(n_h, i + 8192)
        m = surf_mslp[i:j].astype(np.float64)
        a = surf_alt[i:j].astype(np.float64)
        t = (surf_t_f[i:j].astype(np.float64) - 55.0) / 30.0
        d = m - a
        ok = np.isfinite(m) & np.isfinite(a) & np.isfinite(t) & (np.abs(d) <= 12.0)
        t0 = np.where(ok, t, 0.0)
        d0 = np.where(ok, d, 0.0)
        s_w += ok.astype(np.float64).sum(axis=0)
        s_t += t0.sum(axis=0)
        s_t2 += (t0 * t0).sum(axis=0)
        s_d += d0.sum(axis=0)
        s_td += (t0 * d0).sum(axis=0)

    a_coef = np.zeros(n_s, dtype=np.float64)
    b_coef = np.zeros(n_s, dtype=np.float64)
    for s in range(n_s):
        if s_w[s] < min_obs:
            continue
        mat = np.array([[s_w[s] + ridge_a, s_t[s]], [s_t[s], s_t2[s] + ridge_b]], dtype=np.float64)
        sol = np.linalg.solve(mat, np.array([s_d[s], s_td[s]], dtype=np.float64))
        a_coef[s] = np.clip(sol[0], -6.0, 6.0)
        b_coef[s] = np.clip(sol[1], -4.0, 4.0)
    return a_coef.astype(np.float32), b_coef.astype(np.float32)


def eval_clim(normals: np.ndarray, hours: np.ndarray) -> np.ndarray:
    return basis(hours).astype(np.float32) @ normals.T


def build_arctic_features(
    arctic_surf_win: np.ndarray,
    arctic_raob_win: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode Alaska + northern Canada Arctic surface (0,6,12,24h) & RAOB (0,12h) obs."""
    asw = arctic_surf_win.astype(np.float32)  # (B, 4, N_as, 6): mslp, alt, tmpf, dwpf, u, v (abs hPa)
    p_a = np.where(np.isfinite(asw[..., 0]), asw[..., 0], asw[..., 1])
    ok_p = np.isfinite(p_a)
    dp6 = p_a[:, 0] - p_a[:, 1]
    dp12 = p_a[:, 0] - p_a[:, 2]
    dp24 = p_a[:, 0] - p_a[:, 3]
    t_a = asw[..., 2]
    a_sx = np.stack([
        np.where(ok_p[:, 0], np.clip((p_a[:, 0] - 1013.25) / 12.0, -6.0, 6.0), 0.0),
        ok_p[:, 0].astype(np.float32),
        np.where(ok_p[:, 1], np.clip((p_a[:, 1] - 1013.25) / 12.0, -6.0, 6.0), 0.0),
        ok_p[:, 1].astype(np.float32),
        np.where(ok_p[:, 2], np.clip((p_a[:, 2] - 1013.25) / 12.0, -6.0, 6.0), 0.0),
        np.where(ok_p[:, 3], np.clip((p_a[:, 3] - 1013.25) / 12.0, -6.0, 6.0), 0.0),
        np.where(np.isfinite(dp6), np.clip(dp6 / 8.0, -6.0, 6.0), 0.0),
        np.isfinite(dp6).astype(np.float32),
        np.where(np.isfinite(dp12), np.clip(dp12 / 12.0, -6.0, 6.0), 0.0),
        np.isfinite(dp12).astype(np.float32),
        np.where(np.isfinite(dp24), np.clip(dp24 / 15.0, -6.0, 6.0), 0.0),
        np.isfinite(dp24).astype(np.float32),
        np.where(np.isfinite(t_a[:, 0]), np.clip((t_a[:, 0] - 15.0) / 30.0, -5.0, 5.0), 0.0),
        np.isfinite(t_a[:, 0]).astype(np.float32),
        np.where(np.isfinite(asw[:, 0, :, 4]), np.clip(asw[:, 0, :, 4] / 15.0, -5.0, 5.0), 0.0),
        np.where(np.isfinite(asw[:, 0, :, 5]), np.clip(asw[:, 0, :, 5] / 15.0, -5.0, 5.0), 0.0),
        np.where(np.isfinite(t_a[:, 0] - t_a[:, 3]), np.clip((t_a[:, 0] - t_a[:, 3]) / 20.0, -5.0, 5.0), 0.0),
        (np.isfinite(asw[:, 0, :, 0]) | np.isfinite(asw[:, 0, :, 1])).astype(np.float32),
    ], axis=-1).astype(np.float32)

    arw = arctic_raob_win.astype(np.float32)  # (B, 2, N_ar, 2, 3): [500,850] x [z_m,u_kt,v_kt]
    z50, z80 = arw[:, 0, :, 0, 0], arw[:, 0, :, 1, 0]
    z51, z81 = arw[:, 1, :, 0, 0], arw[:, 1, :, 1, 0]
    u50, v50 = arw[:, 0, :, 0, 1], arw[:, 0, :, 0, 2]
    a_rx = np.stack([
        np.where(np.isfinite(z50), np.clip((z50 - 5400.0) / 200.0, -6.0, 6.0), 0.0),
        np.isfinite(z50).astype(np.float32),
        np.where(np.isfinite(z80), np.clip((z80 - 1380.0) / 100.0, -6.0, 6.0), 0.0),
        np.isfinite(z80).astype(np.float32),
        np.where(np.isfinite(u50), np.clip((u50 - 20.0) / 25.0, -5.0, 5.0), 0.0),
        np.where(np.isfinite(v50), np.clip(v50 / 25.0, -5.0, 5.0), 0.0),
        np.where(np.isfinite(z50 - z51), np.clip((z50 - z51) / 150.0, -5.0, 5.0), 0.0),
        np.isfinite(z50 - z51).astype(np.float32),
        np.where(np.isfinite(z80 - z81), np.clip((z80 - z81) / 100.0, -5.0, 5.0), 0.0),
        np.isfinite(z80 - z81).astype(np.float32),
        np.where(np.isfinite(z51), np.clip((z51 - 5400.0) / 200.0, -6.0, 6.0), 0.0),
        np.where(np.isfinite(z81), np.clip((z81 - 1380.0) / 100.0, -6.0, 6.0), 0.0),
    ], axis=-1).astype(np.float32)
    return a_sx, a_rx


def _interp_nqg_knots(knots: Tensor, leads: Tensor) -> tuple[Tensor, Tensor]:
    k_max = knots.size(1) - 1
    pos = (leads.float() / 3.0).clamp(0.0, float(k_max) - 1e-4)
    lo = pos.floor().long()
    hi = (lo + 1).clamp_max(k_max)
    w = (pos - lo.float()).unsqueeze(-1).unsqueeze(-1)
    n_s, ch = knots.size(2), knots.size(3)
    def _g(idx: Tensor) -> Tensor:
        return knots.gather(1, idx[:, :, None, None].expand(-1, -1, n_s, ch))
    cur = (1.0 - w) * _g(lo) + w * _g(hi)
    prev_i = (lo - 1).clamp_min(0)
    next_i = (hi + 1).clamp_max(k_max)
    dt_h = ((next_i - prev_i).float() * 3.0).clamp_min(3.0).unsqueeze(-1).unsqueeze(-1)
    return cur, (_g(next_i) - _g(prev_i)) / (dt_h / 6.0)


class NeuralQGMSLPAdapter(nn.Module):
    """Strictly zero-init adapter mapping frozen NeuralQGCore trajectories to 128-dim extra."""

    def __init__(self, out_dim: int = 128, hidden: int = 96) -> None:
        super().__init__()
        self.register_buffer("scale", torch.from_numpy(NQG_SCALE))
        in_dim = STATE_CHANNELS * 3 + 3  # cur, delta-from-F00, 6h tend + 3 lead feats
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, nqg_knots: Tensor, leads: Tensor) -> Tensor:
        cur, tend = _interp_nqg_knots(nqg_knots, leads)
        f0 = nqg_knots[:, :1]
        lt = leads.float().unsqueeze(-1)
        lfeat = torch.cat(
            (lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0, torch.exp(-lt / 12.0)), dim=-1
        ).unsqueeze(2).expand(-1, -1, nqg_knots.size(2), -1)
        x = torch.cat((
            (cur / self.scale).clamp(-6.0, 6.0),
            ((cur - f0) / self.scale).clamp(-6.0, 6.0),
            (tend / self.scale).clamp(-6.0, 6.0),
            lfeat,
        ), dim=-1)
        return self.out(self.net(x))


class ArcticUpstreamAdapter(nn.Module):
    """Strictly zero-init adapter pooling Alaska + northern Canada obs onto CONUS stations."""

    def __init__(
        self,
        surf_coords: np.ndarray,
        arctic_surf_coords: np.ndarray,
        arctic_raob_coords: np.ndarray,
        out_dim: int = 128,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.as_enc = nn.Sequential(nn.Linear(ARCTIC_SURF_DIM, 32), nn.LayerNorm(32), nn.SiLU())
        self.ar_enc = nn.Sequential(nn.Linear(ARCTIC_RAOB_DIM, 32), nn.LayerNorm(32), nn.SiLU())
        w_as = stencil(arctic_surf_coords, surf_coords, (800, 1800, 3200))
        w_ar = stencil(arctic_raob_coords, surf_coords, (1000, 2200, 3600))
        self.register_buffer("w_as", w_as)  # (N_s, 9, N_as)
        self.register_buffer("w_ar", w_ar)  # (N_s, 9, N_ar)
        in_p = 32 * (w_as.size(1) + w_ar.size(1))
        self.ctx_proj = nn.Sequential(nn.Linear(in_p, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.lead_mlp = nn.Sequential(
            nn.Linear(hidden + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.lead_mlp[-1].weight)
        nn.init.zeros_(self.lead_mlp[-1].bias)

    def forward(
        self,
        arctic_surf_x: Tensor,
        arctic_raob_x: Tensor,
        leads: Tensor,
        q: Tensor,
    ) -> Tensor:
        hs = self.as_enc(arctic_surf_x)
        hr = self.ar_enc(arctic_raob_x)
        w_as_q = self.w_as.index_select(0, q)
        w_ar_q = self.w_ar.index_select(0, q)
        ps = torch.einsum("qks,bsc->bqkc", w_as_q, hs).flatten(2)
        pr = torch.einsum("qks,bsc->bqkc", w_ar_q, hr).flatten(2)
        ctx = self.ctx_proj(torch.cat((ps, pr), dim=-1))  # (B, N_q, hidden)
        bsz, n_l = leads.shape
        lt = leads.float()
        lfeat = torch.stack((
            lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0,
            torch.exp(-lt / 12.0), torch.exp(-lt / 36.0),
        ), dim=-1).unsqueeze(2).expand(bsz, n_l, ctx.size(1), 4)
        ctx_e = ctx.unsqueeze(1).expand(bsz, n_l, ctx.size(1), ctx.size(-1))
        return self.lead_mlp(torch.cat((ctx_e, lfeat), dim=-1))


class MSLPHead(nn.Module):
    """Strictly zero-init spatial residual MSLP head anchored to seasonal normals + altimeter."""

    def __init__(self, extra_dim: int = 128, hidden: int = 128, dropout: float = 0.08) -> None:
        super().__init__()
        # extra (128) + nqg (128) -> fuse -> 128, plus:
        #   p_v35 anom (1) + spatial stencil of (p_v35 - p_clim) (6)
        #   + p_clim_shift (1) + p_clim_delta (1)
        #   + p0_anom (1) + p0_decay (1) + has_mslp (1) + has_alt (1) + dp3/6/12/24 (4)
        #   + station pos (3) + lead_feats (4) + valid clock (4) = 28 scalars
        self.net = nn.Sequential(
            nn.Linear(extra_dim + 28, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden // 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        p_v35: Tensor,
        p_v35_stencil: Tensor,
        extra: Tensor,
        p_clim_f0: Tensor,
        p_clim_fut: Tensor,
        p0_anom: Tensor,
        has_mslp: Tensor,
        has_alt: Tensor,
        dp_feats: Tensor,
        pos_q: Tensor,
        future_basis: Tensor,
        leads: Tensor,
    ) -> Tensor:
        lt = leads.float()
        decay = torch.exp(-lt.unsqueeze(-1) / 42.0)
        clim_shift = (p_clim_fut - 15.0) / 10.0
        clim_delta = (p_clim_fut - p_clim_f0.unsqueeze(1)) / 10.0
        p0_a_n = (p0_anom.unsqueeze(1) / 10.0).expand_as(p_v35)
        p0_d_n = (p0_anom.unsqueeze(1) * decay) / 10.0
        hm = has_mslp.unsqueeze(1).expand_as(p_v35)
        ha = has_alt.unsqueeze(1).expand_as(p_v35)
        dp_e = dp_feats.unsqueeze(1).expand(-1, p_v35.size(1), -1, -1)
        pos_e = pos_q[None, None, :, :].expand(p_v35.size(0), p_v35.size(1), -1, -1)
        lfeat = torch.stack((
            lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0,
            torch.exp(-lt / 12.0), torch.exp(-lt / 36.0),
        ), dim=-1).unsqueeze(2).expand(-1, -1, p_v35.size(2), 4)
        # records.basis columns: 0=const, 1=cos_a, 2=sin_a, 5=cos_d, 6=sin_d
        clk = future_basis[:, :, [1, 2, 5, 6]].unsqueeze(2).expand(-1, -1, p_v35.size(2), 4)
        x = torch.cat((
            extra,
            ((p_v35 - 15.0) / 10.0).unsqueeze(-1),
            p_v35_stencil,
            clim_shift.unsqueeze(-1),
            clim_delta.unsqueeze(-1),
            p0_a_n.unsqueeze(-1),
            p0_d_n.unsqueeze(-1),
            hm.unsqueeze(-1),
            ha.unsqueeze(-1),
            dp_e,
            pos_e,
            lfeat,
            clk,
        ), dim=-1)
        gate = 1.0 - torch.exp(-lt.unsqueeze(-1) / 2.0)
        dp = 35.0 * torch.tanh(self.out(self.net(x)).squeeze(-1)) * gate
        return (p_v35 + dp).clamp(-70.0, 75.0)


class MSLPPlainsNet(nn.Module):
    """Frozen PhysicsPlainsNet (v3.5) + spatial-aware zero-init MSLPHead + NeuralQG/Arctic adapters."""

    def __init__(
        self,
        base: PlainsNet,
        coords: np.ndarray,
        radios: np.ndarray,
        mslp_normals: np.ndarray,
        alt_a: np.ndarray,
        alt_b: np.ndarray,
        *,
        arctic_surf_coords: np.ndarray | None = None,
        arctic_raob_coords: np.ndarray | None = None,
        buoy_dropout: float = 0.0,
        freeze_phys: bool = True,
    ) -> None:
        super().__init__()
        self.freeze_phys = freeze_phys
        self.phys_net = PhysicsPlainsNet(base, coords, radios, buoy_dropout=buoy_dropout, bias_free=True)
        if self.freeze_phys:
            self.phys_net.eval().requires_grad_(False)
        self.register_buffer("mslp_normals", torch.from_numpy(mslp_normals.astype(np.float32)))
        self.register_buffer("alt_a", torch.from_numpy(alt_a.astype(np.float32)))
        self.register_buffer("alt_b", torch.from_numpy(alt_b.astype(np.float32)))
        self.register_buffer("p0_fill_w", stencil(coords, coords, (150,))[:, 0, :])
        self.register_buffer("p35_w", stencil(coords, coords, (250, 750)))  # (N_s, 6, N_s)
        pos_norm = (coords - np.array([-97.0, 40.0, 500.0], np.float32)) / np.array([15.0, 10.0, 700.0], np.float32)
        self.register_buffer("pos_norm", torch.from_numpy(pos_norm.astype(np.float32)))
        self.nqg_adapter = NeuralQGMSLPAdapter(out_dim=128, hidden=96)
        self.use_arctic = arctic_surf_coords is not None and arctic_raob_coords is not None
        if self.use_arctic:
            self.arctic_adapter = ArcticUpstreamAdapter(coords, arctic_surf_coords, arctic_raob_coords, out_dim=128)
        else:
            self.arctic_adapter = None
        self.mslp_head = MSLPHead(extra_dim=128, hidden=128, dropout=0.08)

    def _alt_enriched_pressure(self, surf: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (p_best [B,7,N_s], has_mslp0 [B,N_s], has_alt0 [B,N_s]) in hPa - 1000."""
        mslp = surf[..., 6]
        alt = surf[..., 7]
        tf = surf[..., 0]
        t_norm = ((tf - 55.0) / 30.0).nan_to_num(0.0)
        alt_adj = alt + self.alt_a[None, None, :] + self.alt_b[None, None, :] * t_norm
        p_best = torch.where(torch.isfinite(mslp), mslp, alt_adj)
        return p_best, torch.isfinite(mslp[:, 0]).float(), torch.isfinite(alt[:, 0]).float()

    def _frozen_backbone(self, data: Batch, buoy_seq: Tensor, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b_net = self.phys_net.graft.base
        code, base, _, _, hubs = b_net.inputs(data, q)
        extra = b_net.upstream(code, hubs, data.leads, q) if b_net.upstream is not None else None
        if b_net.daylight is not None:
            extra = extra + b_net.daylight(data.future, q)
        if b_net.evolution is not None:
            dynamic, _ = b_net.evolution(hubs, data.evolution_times, data.leads, data.balloon_leads, q)
            extra = dynamic if extra is None else extra + dynamic
        buoy_surf, _ = self.phys_net.graft.adapter(hubs, buoy_seq, data.leads, data.balloon_leads, q)
        extra = buoy_surf if extra is None else extra + buoy_surf
        extra = extra + self.phys_net.physics(data.surface, data.leads, q)
        raw = b_net.surface_head(code, data.future, data.leads, extra)
        h = data.leads.float()[:, :, None]
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        p_v35 = 15.0 + base[:, None, :, 6] * slow + raw[..., 6] * growth * 9.0
        return p_v35, extra, base

    def forward(
        self,
        data: Batch,
        buoy_seq: Tensor,
        q: Tensor,
        nqg_knots_q: Tensor,
        *,
        arctic_surf_x: Tensor | None = None,
        arctic_raob_x: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        if self.freeze_phys:
            with torch.no_grad():
                p_v35, extra_v35, _ = self._frozen_backbone(data, buoy_seq, q)
        else:
            p_v35, extra_v35, _ = self._frozen_backbone(data, buoy_seq, q)

        # Combine frozen v3.5 dynamic representation with zero-init NeuralQG & Arctic adapters
        extra = extra_v35 + self.nqg_adapter(nqg_knots_q, data.leads)
        if self.arctic_adapter is not None and arctic_surf_x is not None and arctic_raob_x is not None:
            extra = extra + self.arctic_adapter(arctic_surf_x, arctic_raob_x, data.leads, q)

        # Seasonal normal & altimeter-enriched F00 pressure + tendencies
        mn_q = self.mslp_normals.index_select(0, q)
        p_clim_f0 = torch.einsum("bc,qc->bq", data.past[:, 0], mn_q)
        p_clim_fut = torch.einsum("blc,qc->blq", data.future, mn_q)

        # Spatial trough/ridge stencil over (p_v35 - p_clim_fut) / 10 in exact q order!
        p_anom_v35 = (p_v35 - p_clim_fut) / 10.0  # (B, L, N_q)
        w_qq = self.p35_w.index_select(0, q).index_select(2, q)  # (N_q, 6, N_q)
        p_v35_stencil = torch.einsum("qks,bls->blqk", w_qq, p_anom_v35)

        p_best, has_m0, has_a0 = self._alt_enriched_pressure(data.surface)
        p0_raw = p_best[:, 0]
        ok_p0 = torch.isfinite(p0_raw)
        p_clim_all0 = torch.einsum("bc,sc->bs", data.past[:, 0], self.mslp_normals)
        p_raw_a = p0_raw - p_clim_all0
        anom_all0 = p_raw_a.nan_to_num(0.0)
        ok_f = ok_p0.float()
        fill_num = torch.einsum("qs,bs->bq", self.p0_fill_w, anom_all0 * ok_f)
        fill_den = torch.einsum("qs,bs->bq", self.p0_fill_w, ok_f).clamp_min(1e-4)
        p0_anom_q = torch.where(ok_p0, p_raw_a, fill_num / fill_den).index_select(1, q)

        dp_list = []
        for li in (2, 3, 4, 5):
            dp = (p0_raw - p_best[:, li]).index_select(1, q)
            dp_list.append((dp / 8.0).clamp(-6.0, 6.0).nan_to_num(0.0))
        dp_feats = torch.stack(dp_list, dim=-1)

        p_final = self.mslp_head(
            p_v35, p_v35_stencil, extra, p_clim_f0, p_clim_fut, p0_anom_q,
            has_m0.index_select(1, q), has_a0.index_select(1, q),
            dp_feats, self.pos_norm.index_select(0, q), data.future, data.leads,
        )
        return p_final, None


def load_nqg_core(ckpt_path: Path, device: torch.device | str = "cpu") -> tuple[NeuralQGCore, dict]:
    """Load a frozen NeuralQGCore checkpoint (v1 or v2 grid-aware)."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    gcfg = ck.get("grid")
    grid = NeuralQGGrid(**gcfg) if isinstance(gcfg, dict) else NeuralQGGrid()
    hidden = int(ck.get("hidden", 64))
    core = NeuralQGCore(grid=grid, hidden=hidden).to(device)
    state = ck.get("state") or ck.get("state_dict") or ck.get("model")
    if state is None:
        raise ValueError(f"NeuralQGCore checkpoint missing state weights: {list(ck.keys())}")
    core.load_state_dict(state)
    core.eval()
    return core, ck


@torch.inference_mode()
def rollout_nqg_stations(
    core: NeuralQGCore,
    analyzer: NeuralQGAnalyzer,
    state0: np.ndarray,
    ctx: np.ndarray,
    issue_hours: np.ndarray,
    device: torch.device,
    *,
    sample_cfg: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Roll NeuralQGCore F00..F60 (3h steps) and sample all 8 channels at target stations."""
    s0_t = torch.from_numpy(state0.astype(np.float32)).to(device)
    ctx_t = torch.from_numpy(ctx.astype(np.float32)).to(device)
    ih_t = torch.from_numpy(issue_hours.astype(np.int64)).to(device)
    traj = core(s0_t, ctx_t, ih_t, KNOT_LEADS)
    cfg_np = analyzer.surf_sample if sample_cfg is None else sample_cfg
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in cfg_np.items()}
    return sample_sites(traj, s_cfg).permute(0, 1, 3, 2).contiguous().cpu().numpy().astype(np.float32)


def save_mslp_checkpoint(path: Path, model: MSLPPlainsNet, meta: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({
        "version": meta.get("version", MSLP_V1_VERSION),
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }, tmp)
    tmp.replace(path)


def load_mslp_checkpoint(
    path: Path,
    normals: np.ndarray,
    coords: np.ndarray,
    radios: np.ndarray,
    mslp_normals: np.ndarray,
    alt_a: np.ndarray,
    alt_b: np.ndarray,
    device: torch.device | str = "cpu",
    *,
    arctic_surf_coords: np.ndarray | None = None,
    arctic_raob_coords: np.ndarray | None = None,
) -> tuple[MSLPPlainsNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    use_arc = bool(meta.get("use_arctic", False))
    net = MSLPPlainsNet(
        base, coords, radios, mslp_normals, alt_a, alt_b,
        arctic_surf_coords=arctic_surf_coords if use_arc else None,
        arctic_raob_coords=arctic_raob_coords if use_arc else None,
        buoy_dropout=0.0,
    )
    net.load_state_dict(obj["state"], strict=True)
    return net.to(device).eval().requires_grad_(False), meta
