"""SynopticPlainsNet: upstream NDBC buoys + 6h Evolution + wider hubs + spatial dropout.

Addresses two structural bottlenecks of PlainsNet without touching network.py or
the live fart-conus-v2a release:
  1. Blind west/south walls: dedicated BuoyEncoder ingests 20 North Pacific,
     Alaska, and Gulf NDBC buoys (lags 0/6/12/24h, strict right-closed -1h
     availability cutoff from buoys.py) and cross-attends into regional hubs.
  2. Coarse 12h dynamics & narrow hub bottleneck: upgrades Evolution from 5
     12-hour steps to 10 6-hour steps (knots 0, 6, ..., 60), widens hub dim
     from 96 to 144, increases Transport depth to 4 with 8 heads.
  3. Off-airport generalization: built-in 15% station spatial dropout during
     training forces both local encoder and base residual fallback to learn
     cross-station spatial physics rather than station-local persistence.

Observation-only: no NWP, reanalysis, USCRN, or future observations enter inputs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import buoys
from .coverage import HORIZON, NATIONAL
from .network import (
    A_OFFSET,
    A_SCALE,
    FIELDS,
    NA,
    NS,
    S_OFFSET,
    S_SCALE,
    Daylight,
    Decoder,
    Pool,
    Residual,
    difference,
    station_features,
    stencil,
)
from .observations import LEVELS, UPPER
from .records import LAGS, N_COEF, UPPER_LAGS, UPPER_STEPS, Window, basis

VERSION = 1
HUB_DIM = 144
HEADS = 8
EVO_STEP = 6  # 6-hour dynamical transitions (10 steps across 0..60h)
EVO_KNOTS = HORIZON // EVO_STEP + 1  # 11 knots: 0, 6, 12, ..., 60
BUOY_COORDS = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
BUOY_CENTER = np.array([1013.0, 12.0, 9.0, 2.0, 0.0], dtype=np.float32)
BUOY_SCALE = np.array([12.0, 10.0, 10.0, 6.0, 6.0], dtype=np.float32)
BUOY_LAGS = buoys.LAGS  # (0, 6, 12, 24)
BUOY_RAW_CH = buoys.CHANNELS  # 5: PRES, ATMP, DEWP, u, v
BUOY_IN_DIM = len(BUOY_LAGS) * (BUOY_RAW_CH * 2) + (len(BUOY_LAGS) - 1) * BUOY_RAW_CH + 3


class SynopticBatch(NamedTuple):
    surface: Tensor
    upper: Tensor
    buoy: Tensor       # (B, len(BUOY_LAGS), 20, 5) float32, NaN where unavailable
    past: Tensor
    future: Tensor
    leads: Tensor
    age: Tensor
    balloon_times: Tensor
    balloon_leads: Tensor
    evolution_times: Tensor


def make_synoptic_batch(window: Window, buoy_seq: np.ndarray, lead: np.ndarray) -> SynopticBatch:
    """Construct causal inputs including strictly lagged NDBC buoys."""
    age = window.age[:, None]
    h = window.hours[:, None]
    leads = np.broadcast_to(lead, (len(h), lead.shape[-1])).copy()
    aloft = UPPER_STEPS * 12 - age
    evo_t = np.arange(1, EVO_KNOTS, dtype=np.float32)[None, :] * EVO_STEP
    return SynopticBatch(
        torch.from_numpy(window.surface),
        torch.from_numpy(window.upper),
        torch.from_numpy(buoy_seq.astype(np.float32)),
        torch.from_numpy(basis(h - LAGS)),
        torch.from_numpy(basis(h + leads)),
        torch.from_numpy(leads),
        torch.from_numpy(age.astype(np.float32)),
        torch.from_numpy(basis(h + aloft)),
        torch.from_numpy(aloft),
        torch.from_numpy(basis(h + evo_t)),
    )


def extract_buoy_windows(buoy_obs: np.ndarray, buoy_first: int, issues: np.ndarray) -> np.ndarray:
    """Extract causal buoy windows with strict -1h right-closed availability cutoff.

    For issue hour t and lag L in (0, 6, 12, 24), averages buoy hours in
    [t - L - 3, t - L - 1] (identical to ocean.Marine.design, strictly causal).
    Missing observations (e.g. pre-2020 or sensor outages) remain NaN.
    """
    n_t = len(issues)
    out = np.full((n_t, len(BUOY_LAGS), buoys.SITES, BUOY_RAW_CH), np.nan, dtype=np.float32)
    total = len(buoy_obs)
    for li, lag in enumerate(BUOY_LAGS):
        # 3-hour mean ending at t - lag - 1 (no future leakage).
        idx = issues[:, None] - lag - np.array([1, 2, 3]) - buoy_first
        inside = (idx >= 0) & (idx < total)
        safe = idx.clip(0, total - 1)
        vals = buoy_obs[safe]  # (B, 3, 20, 5)
        ok = inside[:, :, None, None] & np.isfinite(vals)
        cnt = ok.sum(axis=1)
        s = np.where(ok, vals, 0.0).sum(axis=1)
        mean = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        out[:, li] = mean
    return out


class WideTransport(nn.Module):
    """Flow-dependent multi-head attention with 8 directional/range heads."""

    def __init__(self, hubs: np.ndarray, dim: int = HUB_DIM, dropout: float = 0.08) -> None:
        super().__init__()
        offsets = difference(hubs, hubs)
        radius = np.array([180, 260, 380, 520, 720, 960, 1280, 1700], dtype=np.float32)
        delta = offsets[None] / radius[:, None, None, None]
        logw = -0.5 * (delta**2).sum(-1)
        self.register_buffer("logw", torch.from_numpy(logw), persistent=False)
        self.register_buffer("distance", torch.from_numpy(delta), persistent=False)
        self.shift = nn.Parameter(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [-0.4, 0.0],
                    [-0.6, 0.6],
                    [-0.6, -0.6],
                    [-0.9, 0.3],
                    [-0.9, -0.3],
                    [-1.2, 0.0],
                    [-1.5, 0.2],
                ]
            )
        )
        self.heads = len(radius)
        self.qkv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3 * dim, bias=False))
        self.out = nn.Linear(dim, dim)
        self.update = Residual(dim, dropout)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        keys = self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = keys.permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.logw + (self.distance * self.shift[:, None, None, :]).sum(-1)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.update(x + self.out(ctx.transpose(1, 2).reshape(b, n, d)))


class BuoyCrossAttention(nn.Module):
    """Cross-attend offshore Pacific/Alaska/Gulf buoy histories into regional hubs."""

    def __init__(self, hubs: np.ndarray, dim: int = HUB_DIM, dropout: float = 0.08) -> None:
        super().__init__()
        self.register_buffer("b0", torch.tensor(BUOY_CENTER, dtype=torch.float32), persistent=False)
        self.register_buffer("bd", torch.tensor(BUOY_SCALE, dtype=torch.float32), persistent=False)
        self.register_buffer("bpos", station_features(BUOY_COORDS), persistent=False)
        # Prefer western/Gulf hubs closest to the incoming buoy track.
        delta = difference(BUOY_COORDS, hubs) / 1400.0  # (H, 20, 2)
        bias = -0.5 * (delta**2).sum(-1)  # (H, 20)
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)), persistent=False)
        self.encode = nn.Sequential(
            nn.Linear(BUOY_IN_DIM, 96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, dim),
        )
        self.heads = 4
        self.q_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False))
        self.kv_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2, bias=False))
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.tensor(-2.0))  # start gentle so missing-buoy mode is rock-solid

    def forward(self, hubs: Tensor, buoy: Tensor) -> Tensor:
        b, n_h, d = hubs.shape
        # buoy: (B, L, S, 5)
        ok = torch.isfinite(buoy)
        raw = ((buoy - self.b0) / self.bd).clamp(-5.0, 5.0).nan_to_num(0.0)
        tend = (raw[:, :1] - raw[:, 1:]).clamp(-5.0, 5.0)
        tend_ok = (ok[:, :1] & ok[:, 1:]).float()
        tend = tend * tend_ok
        feat = torch.cat(
            (
                raw.transpose(1, 2).flatten(2),
                ok.float().transpose(1, 2).flatten(2),
                tend.transpose(1, 2).flatten(2),
                self.bpos.expand(b, -1, -1),
            ),
            dim=-1,
        )
        enc = self.encode(feat)  # (B, 20, d)
        site_has_any = ok.any(dim=1).any(dim=-1)  # (B, 20)
        batch_has_any = site_has_any.any(dim=-1)  # (B,)
        if not batch_has_any.any():
            return hubs
        q = self.q_proj(hubs).view(b, n_h, self.heads, d // self.heads).transpose(1, 2)
        kv = self.kv_proj(enc).view(b, buoys.SITES, 2, self.heads, d // self.heads)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        # Mask out absent buoys cleanly while keeping attention numerically safe.
        mask = self.bias[None, None, :, :].expand(b, self.heads, -1, -1).clone()
        absent = ~site_has_any[:, None, None, :]
        mask = mask.masked_fill(absent, -20.0)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        delta = self.out(ctx.transpose(1, 2).reshape(b, n_h, d))
        alpha = torch.sigmoid(self.gate) * batch_has_any.float()[:, None, None]
        return hubs + alpha * delta


class Evolution6h(nn.Module):
    """6-hour dynamical transition over regional hubs (10 steps across 0..60h)."""

    def __init__(self, coords: np.ndarray, hubs: np.ndarray, n_upper: int, dim: int, dropout: float) -> None:
        super().__init__()
        self.n_upper = n_upper
        self.register_buffer("knots", torch.arange(EVO_KNOTS) * float(EVO_STEP), persistent=False)
        self.register_buffer("local", stencil(hubs, coords, (175,))[:, 0], persistent=False)
        self.clock = nn.Sequential(nn.Linear(N_COEF + 1, 64), nn.SiLU(), nn.Linear(64, dim))
        self.transition = WideTransport(hubs, dim, dropout)
        self.gate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Sigmoid())
        self.read = nn.LayerNorm(dim)
        self.surface = nn.Linear(dim, 128)
        self.upper = nn.Linear(dim, 128)

    def forward(
        self, hubs: Tensor, hours: Tensor, lead: Tensor, aloft: Tensor, ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        timing = self.clock(torch.cat((hours, self.knots[1:, None].expand(len(hubs), -1, -1) / 60.0), -1))
        state = hubs
        history = [state]
        for clock in timing.unbind(1):
            candidate = self.transition(state + clock[:, None])
            state = state + self.gate(state) * (candidate - state)
            history.append(state)
        series = self.read(torch.stack(history, 1))
        surface = self.local[ids] @ series
        air = series[:, :, : self.n_upper]

        def interp(source: Tensor, requested: Tensor, width: float) -> Tensor:
            clk = (requested[..., None] - self.knots[: source.size(1)]) / width
            coeff = torch.softmax(-0.5 * clk.square(), -1)
            return (coeff @ source.flatten(2)).unflatten(-1, source.shape[2:])

        return self.surface(interp(surface, lead, 3.8)), self.upper(interp(air, aloft, 4.0))


class SynopticUpstream(nn.Module):
    """Adaptive upstream steering over wider HUB_DIM regional states."""

    def __init__(self, coords: np.ndarray, hubs: np.ndarray, dim: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.knots, self.dim = 6, HORIZON // 12 + 1, 16
        hours = np.arange(self.knots)[:, None, None, None, None] * 12
        path = np.array([[0, 0], [-17, 13], [-17, -13], [-5, -30], [-35, 0], [-55, 0]])
        radius = np.array([3.0, 7.0, 7.0, 11.0, 13.0, 22.0])
        width = 135 + radius[:, None, None, None] * hours
        delta = difference(hubs, coords)[None, None] - path[:, None, None, :] * hours
        bias = -0.5 * ((delta / width) ** 2).sum(-1)
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)), persistent=False)
        self.register_buffer("knots_h", torch.arange(self.knots) * 12.0, persistent=False)
        self.query = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 96))
        self.kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 192, bias=False))
        self.phase = nn.Parameter(torch.randn(self.knots, self.heads, 1, self.dim) * 0.12)
        self.project = nn.Sequential(nn.Dropout(dropout), nn.Linear(96, 128))
        xy = (hubs[:, :2] - [-97.0, 40.0]) * [85.2, 111.2] / 800.0
        change = 2 * hours / (hours + 12) * (math.sqrt(self.dim) * 800 / width)
        self.register_buffer("xy", torch.tensor(xy, dtype=torch.float32), persistent=False)
        self.register_buffer("gain", torch.tensor(change[..., 0].transpose(1, 0, 2, 3), dtype=torch.float32), persistent=False)
        self.steer = nn.Sequential(
            nn.LayerNorm(160), nn.Linear(160, 64), nn.SiLU(), nn.Linear(64, self.heads * self.knots * 2)
        )
        nn.init.zeros_(self.steer[-1].weight)
        nn.init.zeros_(self.steer[-1].bias)

    def forward(self, code: Tensor, hubs: Tensor, leads: Tensor, ids: Tensor) -> Tensor:
        b, n = code.shape[:2]
        q = self.query(code).view(b, n, self.heads, self.dim).transpose(1, 2)
        q = (q[:, None] + self.phase).transpose(1, 2).flatten(2, 3)
        kv = self.kv(hubs).view(b, len(hubs[0]), 2, self.heads, self.dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        disp = self.steer(code).view(b, n, self.heads, self.knots, 2).tanh()
        drift = disp.permute(0, 2, 3, 1, 4) * self.gain
        q = torch.cat((q[..., :-2], drift.flatten(2, 3)), dim=-1)
        k = torch.cat((k[..., :-2], self.xy.expand(b, self.heads, -1, 2)), dim=-1)
        bias = self.bias.index_select(2, ids).transpose(0, 1).flatten(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attended = attended.transpose(1, 2).reshape(b, self.knots, n, 96)
        coeff = torch.softmax(-0.5 * ((leads.unsqueeze(-1) - self.knots_h) / 6.7).square(), dim=-1)
        return (coeff @ self.project(attended).flatten(2)).view(b, leads.size(1), n, 128)


class SynopticPlainsNet(nn.Module):
    """Upgraded observation-only national model with buoys, 6h Evolution, and spatial dropout."""

    def __init__(
        self,
        coords: np.ndarray,
        radios: np.ndarray,
        normals: np.ndarray,
        depth: int = 4,
        hub_dim: int = HUB_DIM,
        dropout: float = 0.08,
        spatial_drop: float = 0.15,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.hub_dim = hub_dim
        self.dropout = dropout
        self.spatial_drop = spatial_drop
        # Build continental hub graph (same base as national PlainsNet + extra western edge nodes).
        gx, gy = np.meshgrid(np.arange(-126, -65, 4), np.arange(24, 52, 3))
        candidates = np.column_stack((gx.ravel(), gy.ravel()))

        def nearest(src: np.ndarray) -> np.ndarray:
            delta = (candidates[:, None] - src[None, :, :2]) * [86, 111]
            return np.sqrt(np.sum(delta * delta, -1).min(1))

        loc = candidates[(nearest(coords) < 260) & (nearest(radios) > 130)]
        mesh = np.column_stack((loc, np.full(len(loc), 400)))
        hubs = np.vstack([radios, mesh]).astype(np.float32)
        self.n_raob = len(radios)
        self.n_hubs = len(hubs)
        self.register_buffer("normals", torch.from_numpy(normals))
        self.register_buffer("spos", station_features(coords), persistent=False)
        self.register_buffer("hpos", station_features(hubs), persistent=False)
        for name, vals in (
            ("s0", S_OFFSET),
            ("sd", S_SCALE),
            ("a0", A_OFFSET),
            ("ad", A_SCALE),
        ):
            self.register_buffer(name, torch.tensor(vals, dtype=torch.float32), persistent=False)

        changes = (len(LAGS) - 1) * 8
        self.encode_s = nn.Sequential(
            nn.Linear(len(LAGS) * (NS + 8) + 3 + N_COEF + changes, 112),
            nn.SiLU(),
            nn.Linear(112, 64),
        )
        self.encode_a = nn.Sequential(
            nn.Linear(len(UPPER_LAGS) * NA * 2 + 4 + N_COEF, 144),
            nn.SiLU(),
            nn.Linear(144, 96),
        )
        self.near = Pool(coords, coords, (65, 145, 325), 64, 24, 80)
        self.air = Pool(radios, hubs, (300, 650), 96, 36, 80)
        self.low = Pool(coords, hubs, (155, 375), 64, 32, 80)
        self.buoy_attn = BuoyCrossAttention(hubs, hub_dim, dropout)
        self.regional_in = nn.Sequential(nn.Linear(80 + 80 + 3 + N_COEF + 1, hub_dim), nn.SiLU())
        self.regional = nn.ModuleList([WideTransport(hubs, hub_dim, dropout) for _ in range(depth)])
        self.to_surface = Pool(hubs, coords, (145, 375, 800), hub_dim, 48, 128)
        self.combine = nn.Sequential(
            nn.Linear(64 + 80 + 128 + 7 + 3 + N_COEF, 160),
            nn.SiLU(),
            Residual(160, dropout),
            Residual(160, dropout),
        )
        self.upstream = SynopticUpstream(coords, hubs, hub_dim, dropout)
        self.daylight = Daylight(coords)
        self.evolution = Evolution6h(coords, hubs, len(radios), hub_dim, dropout)
        self.surface_head = Decoder(160, 128, len(FIELDS))
        self.balloon_head = Decoder(hub_dim + 96, 128, NA)
        with torch.no_grad():
            self.surface_head.head[-1].bias[8:] = torch.tensor(
                [2.0, 0.0, -3.0, 0.0, -4.0, -4.0, -3.0, -3.0, -3.0, -2.0]
            )

    def normal(self, times: Tensor, q: Tensor | None = None) -> Tensor:
        coef = self.normals if q is None else self.normals.index_select(0, q)
        return (times @ coef.flatten(0, 1).T).unflatten(-1, (coef.shape[0], 2))

    def forward(self, data: SynopticBatch, q: Tensor) -> tuple[Tensor, Tensor]:
        s, a = data.surface, data.upper
        b = s.size(0)
        if self.training:
            # Spatial dropout: hide 15% of stations across ALL lags so the model
            # must generalize to uncataloged/off-airport locations (e.g., USCRN).
            if self.spatial_drop > 0:
                hide = torch.rand((b, 1, s.shape[2], 1), device=s.device) < self.spatial_drop
                s = s.masked_fill(hide, float("nan"))
            # Additional random missingness simulating intermittent sensor outages.
            s = s.masked_fill(torch.rand((b, 1, s.shape[2], 1), device=s.device) < 0.04, float("nan"))
            a = a.masked_fill(torch.rand((b, a.shape[1], self.n_raob, 1, 1), device=a.device) < 0.12, float("nan"))

        anom = s[..., :2] - self.normal(data.past)
        raw = ((s - self.s0) / self.sd).clamp(-5, 5)
        flags = torch.isfinite(s[..., [0, 2, 6, 7, 8, 9]]).float()
        se = torch.cat((torch.nan_to_num(raw), torch.nan_to_num(anom / 12), flags), dim=-1)
        values = torch.cat((anom / 6.0, raw[..., 2:5], raw[..., 6:8] * 3.0, raw[..., 9:10]), dim=-1)
        tendency = (values[:, :1] - values[:, 1:]).clamp(-5, 5).nan_to_num()
        se = torch.cat((se.transpose(1, 2).flatten(2), tendency.transpose(1, 2).flatten(2)), dim=-1)
        now = data.past[:, 0:1, :]
        local = self.encode_s(
            torch.cat([se, self.spos.expand(b, -1, -1), now.expand(-1, len(self.spos), -1)], dim=-1)
        )
        up = ((a - self.a0) / self.ad).clamp(-5, 5)
        ue = torch.cat((torch.nan_to_num(up), torch.isfinite(up).float()), dim=-1).transpose(1, 2).flatten(2)
        synoptic = torch.cat((now, data.age[:, :, None] / 12), dim=2)
        sounding = self.encode_a(
            torch.cat((ue, self.hpos[: self.n_raob].expand(b, -1, -1), synoptic.expand(-1, self.n_raob, -1)), dim=-1)
        )
        hubs = self.regional_in(
            torch.cat(
                (self.low(local), self.air(sounding), self.hpos.expand(b, -1, -1), synoptic.expand(-1, self.n_hubs, -1)),
                dim=-1,
            )
        )
        # Inject upstream Pacific/Alaska/Gulf buoy signal before regional transport!
        hubs = self.buoy_attn(hubs, data.buoy)
        for layer in self.regional:
            hubs = layer(hubs)

        base = torch.cat((anom[:, 0], s[:, 0, :, 2:7] - self.s0[2:7]), dim=-1)
        w = self.near.weights.index_select(0, q)[:, 0]
        fallback = (w @ torch.nan_to_num(base)) / (w @ torch.isfinite(base).float()).clamp_min(0.025)
        observed = base.index_select(1, q)
        base = torch.where(torch.isfinite(observed), observed, fallback)
        code = self.combine(
            torch.cat(
                (
                    local.index_select(1, q),
                    self.near(local, q),
                    self.to_surface(hubs, q),
                    base / 10,
                    self.spos[q].expand(b, -1, -1),
                    now.expand(-1, len(q), -1),
                ),
                dim=-1,
            )
        )
        extra = self.upstream(code, hubs, data.leads, q) + self.daylight(data.future, q)
        dynamic, evolving_air = self.evolution(hubs, data.evolution_times, data.leads, data.balloon_leads, q)
        extra = extra + dynamic
        raw_out = self.surface_head(code, data.future, data.leads, extra)
        h = data.leads.float()[:, :, None, None]
        quick = torch.exp(-h / 8)
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        td = self.normal(data.future, q) + base[:, None, :, :2] * slow + raw_out[..., :2] * growth * 12
        wind = self.s0[2:6] + base[:, None, :, 2:6] * quick + raw_out[..., 2:6] * growth * 10
        p = 15 + base[:, None, :, 6:7] * slow + raw_out[..., 6:7] * growth * 9
        sky = raw_out[..., 7:8].sigmoid() * 100
        vis = raw_out[..., 8:9].sigmoid() * 10
        spread = growth * F.softplus(raw_out[..., 9:10]) * 10 + 0.35
        prob = raw_out[..., 10:11].sigmoid()
        amount = 0.01 + 0.075 * F.softplus(raw_out[..., 11:12])
        surface = torch.cat((td, wind, p, sky, vis, spread, prob, amount, raw_out[..., 12:].sigmoid()), dim=-1)
        aloft = torch.cat((hubs[:, : self.n_raob], sounding), -1)
        ua = self.balloon_head(aloft, data.balloon_times, data.balloon_leads, evolving_air)
        weight = torch.exp(-data.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + torch.nan_to_num(up[:, 0])[:, None] * weight
        return surface, self.a0 + self.ad * prediction


def save_checkpoint(net: SynopticPlainsNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(
        {
            "version": VERSION,
            "depth": net.depth,
            "hub_dim": net.hub_dim,
            "dropout": net.dropout,
            "spatial_drop": net.spatial_drop,
            "state": state,
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(
    path: Path, coords: np.ndarray, radios: np.ndarray, device: str | torch.device = "cpu"
) -> tuple[SynopticPlainsNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION:
        raise ValueError("Incompatible SynopticPlainsNet checkpoint")
    net = SynopticPlainsNet(
        coords,
        radios,
        obj["state"]["normals"].numpy(),
        depth=obj["depth"],
        hub_dim=obj["hub_dim"],
        dropout=obj["dropout"],
        spatial_drop=obj["spatial_drop"],
    )
    net.load_state_dict(obj["state"], strict=True)
    return net.to(device).eval().requires_grad_(False), obj["meta"]
