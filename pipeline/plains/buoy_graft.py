"""Zero-initialized NDBC ocean buoy cross-attention adapter grafted onto v2a PlainsNet.

Preserves fart-conus-v2a's proven ~950K-parameter weights intact while grafting a
lean (~95K-parameter) residual cross-attention pathway from the 20 moored North
Pacific, Alaska, and Gulf NDBC buoys (lags 0/6/12/24h, strict -1h cutoff).

Key safety invariants:
  1. Zero-init output projection -> at step 0, output matches v2a bit-for-bit.
  2. Smooth lead-ramp gate (0.0 through F06, ramping smoothly to 1.0 by F24) ->
     eliminates short-range buoy perturbation on interior/rural stations (USCRN).
  3. Graceful outage fallback -> returns exact 0 residual if all buoys are NaN.

Observation-only: no HRRR, NWP, reanalysis, or USCRN inputs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .coverage import NATIONAL
from .network import Batch, PlainsNet, difference, stencil
from .synoptic_net import (
    BUOY_CENTER,
    BUOY_COORDS,
    BUOY_IN_DIM,
    BUOY_SCALE,
)

VERSION = 1
ADAPTER_DIM = 64
HEADS = 4
RAMP_START = 6.0   # exact 0 residual through F06
RAMP_SPAN = 18.0   # full 1.0 weight by F24


def hub_coords(coords: np.ndarray, radios: np.ndarray) -> np.ndarray:
    """Reproduce PlainsNet's exact continental hub coordinates without touching network.py."""
    lon, lat = np.meshgrid(np.arange(-106, -86, 2.5), np.arange(35, 46, 2))
    mesh = np.column_stack((lon.ravel(), lat.ravel(), np.full(lon.size, 400)))
    if NATIONAL:
        gx, gy = np.meshgrid(np.arange(-124, -66, 4), np.arange(25, 50, 3))
        candidates = np.column_stack((gx.ravel(), gy.ravel()))

        def nearest(src: np.ndarray) -> np.ndarray:
            delta = (candidates[:, None] - src[None, :, :2]) * [86, 111]
            return np.sqrt(np.sum(delta * delta, -1).min(1))

        loc = candidates[(nearest(coords) < 245) & (nearest(radios) > 130)]
        mesh = np.column_stack((loc, np.full(len(loc), 400)))
    return np.vstack([radios, mesh]).astype(np.float32)


def lead_ramp(leads: Tensor) -> Tensor:
    """Smoothstep ramp: 0.0 for h<=6, smoothly reaching 1.0 at h>=24."""
    t = ((leads.float() - RAMP_START) / RAMP_SPAN).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class BuoyGraftAdapter(nn.Module):
    """Cross-attend from continental hubs to 20 NDBC buoys and project to query stations."""

    def __init__(
        self,
        coords: np.ndarray,
        radios: np.ndarray,
        hub_dim: int = 96,
        out_dim: int = 128,
        dim: int = ADAPTER_DIM,
        heads: int = HEADS,
        dropout: float = 0.12,
        buoy_dropout: float = 0.15,
        bias_free: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.buoy_dropout = buoy_dropout
        self.bias_free = bias_free
        hubs = hub_coords(coords, radios)
        self.n_hubs = len(hubs)
        self.n_raob = len(radios)

        self.register_buffer("b_center", torch.from_numpy(BUOY_CENTER), persistent=False)
        self.register_buffer("b_scale", torch.from_numpy(BUOY_SCALE), persistent=False)
        bpos = (BUOY_COORDS - np.array([-120.0, 42.0, 0.0], dtype=np.float32)) / np.array([25.0, 14.0, 1.0], dtype=np.float32)
        self.register_buffer("bpos", torch.from_numpy(bpos), persistent=False)
        # Spatial distance bias from each hub to each buoy (km).
        delta = difference(BUOY_COORDS, hubs)  # (N_hubs, 20, 2)
        dist_km = np.hypot(delta[..., 0], delta[..., 1]).astype(np.float32)
        scales = np.array([1200.0, 2200.0, 3200.0, 4500.0], dtype=np.float32)
        bias = -0.5 * (dist_km[None] / scales[:, None, None]) ** 2
        self.register_buffer("dist_bias", torch.from_numpy(bias), persistent=False)
        # Smooth projection from hubs to surface query stations (matches PlainsNet local scale).
        self.register_buffer("to_q", stencil(hubs, coords, (320,))[:, 0], persistent=False)

        self.encode_b = nn.Sequential(
            nn.Linear(BUOY_IN_DIM, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim, elementwise_affine=not bias_free),
        )
        self.q_proj = nn.Sequential(nn.LayerNorm(hub_dim), nn.Linear(hub_dim, dim, bias=False))
        self.kv_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2, bias=False))
        self.mix = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim, bias=not bias_free),
            nn.SiLU(),
        )
        # Lead-dependent modulation over the gated residual (F06 -> F60).
        self.lead_mod = nn.Sequential(
            nn.Linear(3, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim if bias_free else dim * 2),
        )
        # Strictly zero-initialized output projections -> exact v2a parity at step 0!
        self.out_surface = nn.Linear(dim, out_dim, bias=not bias_free)
        nn.init.zeros_(self.out_surface.weight)
        if self.out_surface.bias is not None:
            nn.init.zeros_(self.out_surface.bias)
        self.out_air = nn.Linear(dim, out_dim, bias=not bias_free)
        nn.init.zeros_(self.out_air.weight)
        if self.out_air.bias is not None:
            nn.init.zeros_(self.out_air.bias)

    def _encode_buoys(self, buoy_seq: Tensor) -> tuple[Tensor, Tensor]:
        """Encode (B, 4, 20, 5) buoy history into (B, 20, dim) tokens and (B, 20) valid mask."""
        b, n_lags, n_sites, _ = buoy_seq.shape
        raw = ((buoy_seq - self.b_center) / self.b_scale).clamp(-5.0, 5.0)
        ok = torch.isfinite(buoy_seq)
        # Random buoy station dropout during training improves robustness to outages.
        if self.training and self.buoy_dropout > 0:
            drop_site = torch.rand((b, 1, n_sites, 1), device=buoy_seq.device) < self.buoy_dropout
            drop_all = (torch.rand((b, 1, 1, 1), device=buoy_seq.device) < 0.08)
            keep = ~(drop_site | drop_all)
            ok = ok & keep
            raw = raw.masked_fill(~keep, 0.0)
        raw_clean = torch.nan_to_num(raw, nan=0.0)
        tend = (raw_clean[:, :1] - raw_clean[:, 1:]).clamp(-5.0, 5.0)
        tend_ok = ok[:, :1] & ok[:, 1:]
        tend = torch.where(tend_ok, tend, torch.zeros_like(tend))

        vals = raw_clean.transpose(1, 2).reshape(b, n_sites, -1)
        flgs = ok.float().transpose(1, 2).reshape(b, n_sites, -1)
        tnds = tend.transpose(1, 2).reshape(b, n_sites, -1)
        pos = self.bpos.expand(b, -1, -1)
        feats = torch.cat((vals, flgs, tnds, pos), dim=-1)
        valid_site = ok.any(dim=1).any(dim=-1)  # (B, 20)
        tokens = self.encode_b(feats) * valid_site.unsqueeze(-1).float()
        return tokens, valid_site

    def forward(
        self,
        hubs: Tensor,
        buoy_seq: Tensor,
        leads: Tensor,
        balloon_leads: Tensor,
        ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        b, n_h, _ = hubs.shape
        l_s = leads.size(1)
        l_a = balloon_leads.size(1)
        n_q = ids.numel()

        tokens, valid_site = self._encode_buoys(buoy_seq)
        has_any = valid_site.any(dim=-1)  # (B,)
        if not has_any.any():
            return (
                hubs.new_zeros((b, l_s, n_q, self.out_surface.out_features)),
                hubs.new_zeros((b, l_a, self.n_raob, self.out_air.out_features)),
            )

        q = self.q_proj(hubs).view(b, n_h, self.heads, self.dim // self.heads).transpose(1, 2)
        kv = self.kv_proj(tokens).view(b, tokens.size(1), 2, self.heads, self.dim // self.heads)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

        # Combine spatial distance bias with per-buoy availability mask (avoid -inf rows).
        # For samples with has_any==False, unmask buoy 0 temporarily and zero the output after.
        safe_valid = valid_site.clone()
        safe_valid[~has_any, 0] = True
        mask_bias = torch.where(
            safe_valid[:, None, None, :],
            hubs.new_tensor(0.0),
            hubs.new_tensor(-1.0e4),
        )
        attn_bias = self.dist_bias.unsqueeze(0) + mask_bias
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        ctx = self.mix(ctx.transpose(1, 2).reshape(b, n_h, self.dim))
        ctx = ctx * has_any[:, None, None].float()  # exact 0 when all buoys missing

        # Project hub-level buoy context to surface query stations.
        w = self.to_q.index_select(0, ids)  # (N_q, N_hubs)
        surf_ctx = torch.matmul(w, ctx)     # (B, N_q, dim)

        # Smooth lead modulation + strict 0..F06 zero ramp.
        lt = leads.float().unsqueeze(-1)
        lfeat = torch.cat((lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0, (lt / 24.0).clamp(0.0, 3.0)), dim=-1)
        if self.bias_free:
            gam = self.lead_mod(lfeat)
            surf_h = surf_ctx.unsqueeze(1) * (1.0 + 0.5 * torch.tanh(gam.unsqueeze(2)))
        else:
            gam, bet = self.lead_mod(lfeat).chunk(2, dim=-1)  # (B, L, dim)
            surf_h = surf_ctx.unsqueeze(1) * (1.0 + gam.unsqueeze(2)) + bet.unsqueeze(2)
        ramp_s = lead_ramp(leads)[:, :, None, None]
        surf_res = self.out_surface(surf_h) * ramp_s * has_any[:, None, None, None].float()

        # Upper-air residual at radiosonde nodes.
        air_ctx = ctx[:, : self.n_raob]  # (B, n_raob, dim)
        la = balloon_leads.float().unsqueeze(-1)
        afeat = torch.cat((la / 60.0, torch.log1p(la.clamp_min(0.0)) / 4.0, (la / 24.0).clamp(0.0, 3.0)), dim=-1)
        if self.bias_free:
            agam = self.lead_mod(afeat)
            air_h = air_ctx.unsqueeze(1) * (1.0 + 0.5 * torch.tanh(agam.unsqueeze(2)))
        else:
            agam, abet = self.lead_mod(afeat).chunk(2, dim=-1)
            air_h = air_ctx.unsqueeze(1) * (1.0 + agam.unsqueeze(2)) + abet.unsqueeze(2)
        ramp_a = lead_ramp(balloon_leads)[:, :, None, None]
        air_res = self.out_air(air_h) * ramp_a * has_any[:, None, None, None].float()
        return surf_res, air_res


class BuoyGraftedPlainsNet(nn.Module):
    """Wraps a frozen or fine-tuned fart-conus-v2a PlainsNet with BuoyGraftAdapter."""

    def __init__(
        self,
        base: PlainsNet,
        coords: np.ndarray,
        radios: np.ndarray,
        buoy_dropout: float = 0.15,
        bias_free: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.adapter = BuoyGraftAdapter(coords, radios, buoy_dropout=buoy_dropout, bias_free=bias_free)
        if self.adapter.n_hubs != len(base.hpos):
            raise ValueError(f"Hub count mismatch: adapter={self.adapter.n_hubs} vs base={len(base.hpos)}")

    def forward(self, data: Batch, buoy_seq: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
        b_net = self.base
        code, base, aloft, profile, hubs = b_net.inputs(data, q)
        extra = b_net.upstream(code, hubs, data.leads, q) if b_net.upstream is not None else None
        if b_net.daylight is not None:
            extra = extra + b_net.daylight(data.future, q)
        evolving_air = None
        if b_net.evolution is not None:
            dynamic, evolving_air = b_net.evolution(
                hubs, data.evolution_times, data.leads, data.balloon_leads, q
            )
            extra = dynamic if extra is None else extra + dynamic

        buoy_surf, buoy_air = self.adapter(hubs, buoy_seq, data.leads, data.balloon_leads, q)
        extra = buoy_surf if extra is None else extra + buoy_surf
        evolving_air = buoy_air if evolving_air is None else evolving_air + buoy_air

        raw = b_net.surface_head(code, data.future, data.leads, extra)
        h = data.leads.float()[:, :, None, None]
        quick = torch.exp(-h / 8)
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        td = b_net.normal(data.future, q) + base[:, None, :, :2] * slow + raw[..., :2] * growth * 12
        wind = b_net.s0[2:6] + base[:, None, :, 2:6] * quick + raw[..., 2:6] * growth * 10
        p = 15 + base[:, None, :, 6:7] * slow + raw[..., 6:7] * growth * 9
        sky = raw[..., 7:8].sigmoid() * 100
        vis = raw[..., 8:9].sigmoid() * 10
        spread = growth * F.softplus(raw[..., 9:10]) * 10 + 0.35
        prob = raw[..., 10:11].sigmoid()
        amount = 0.01 + 0.075 * F.softplus(raw[..., 11:12])
        surface = torch.cat(
            (td, wind, p, sky, vis, spread, prob, amount, raw[..., 12:].sigmoid()),
            dim=-1,
        )
        ua = b_net.balloon_head(aloft, data.balloon_times, data.balloon_leads, evolving_air)
        from .observations import LEVELS, UPPER

        weight = torch.exp(-data.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + profile[:, None] * weight
        return surface, b_net.a0 + b_net.ad * prediction


def save_graft_checkpoint(model: BuoyGraftedPlainsNet, path: Path, meta: dict) -> None:
    """Save only the adapter state + optional fine-tuned surface_head + metadata."""
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": VERSION,
            "adapter_state": {k: v.detach().cpu() for k, v in model.adapter.state_dict().items()},
            "surface_head_state": {k: v.detach().cpu() for k, v in model.base.surface_head.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_graft_checkpoint(
    base_member_path: Path, graft_path: Path, coords: np.ndarray, radios: np.ndarray, device: str | torch.device = "cpu"
) -> tuple[BuoyGraftedPlainsNet, dict]:
    from .training import restore

    base_net, _ = restore(base_member_path)
    obj = torch.load(graft_path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION:
        raise ValueError("Incompatible BuoyGraft checkpoint")
    model = BuoyGraftedPlainsNet(base_net, coords, radios, buoy_dropout=0.0)
    model.adapter.load_state_dict(obj["adapter_state"], strict=True)
    model.base.surface_head.load_state_dict(obj["surface_head_state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]
