"""A multiscale neural network for forecasting directly from observations.

Station histories feed regional nodes through distance-weighted averages and
spatial derivatives. Attention between nodes carries upstream information.
A continuous lead-time decoder predicts local weather at each requested lead.
A second decoder is supervised only when balloons actually fly.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .coverage import HORIZON, NATIONAL
from .observations import LEVELS, SURFACE, UPPER
from .records import LAGS, N_COEF, UPPER_LAGS, UPPER_STEPS, Window, basis

# Internal units match observations.py, including the 1000 hPa pressure offset.
FIELDS = (
    "t",
    "td",
    "u",
    "v",
    "speed",
    "peak",
    "mslp",
    "sky",
    "vis",
    "sigma",
    "pop",
    "wet_amount",
    "snow",
    "thunder",
    "low_ceil",
    "low_vis",
    "wind30",
    "pop6",
)
NS = len(SURFACE)
NA = len(LEVELS) * len(UPPER)
S_OFFSET = [54, 40, 1, 0, 9, 11, 15, 15, 0, 38, 9, 9, 0.1, 0.01, 0, 0.01]
S_SCALE = [23, 22, 8, 9, 6, 9, 9, 9, 0.08, 45, 2, 5, 0.4, 0.25, 0.2, 0.2]
A_OFFSET = [
    [10, 2, 4, 0, 780],
    [8, -2, 8, 0, 1480],
    [0, -13, 16, 0, 3060],
    [-16, -31, 27, 0, 5680],
    [-27, -42, 34, 0, 7320],
    [-42, -56, 42, 0, 9330],
    [-50, -64, 47, 0, 10540],
    [-55, -71, 50, 0, 11980],
]
A_SCALE = [
    [12, 12, 14, 16, 70],
    [11, 13, 14, 17, 80],
    [10, 14, 16, 19, 105],
    [8, 13, 22, 24, 170],
    [8, 12, 27, 29, 215],
    [7, 11, 31, 35, 260],
    [6, 10, 34, 37, 285],
    [6, 9, 31, 34, 295],
]


def difference(sources: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Relative east/north displacement in km for each directed edge."""
    dx, dy = (sources[None, :, :2] - queries[:, None, :2]).transpose(2, 0, 1)
    dx *= np.cos(np.radians((sources[None, :, 1] + queries[:, None, 1]) * 0.5))
    return np.stack([dx, dy], axis=-1) * 111.2


def stencil(sources: np.ndarray, queries: np.ndarray, radii: tuple[int, ...]) -> Tensor:
    """Normalized means and east/north contrasts at each physical scale."""
    delta = difference(sources, queries).astype(float)
    rows = []
    for radius in radii:
        d = delta / radius
        logw = -0.5 * (d * d).sum(-1)
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        centered = d - (w[..., None] * d).sum(axis=1, keepdims=True)
        rows.extend((w, w * centered[:, :, 0], w * centered[:, :, 1]))
    return torch.from_numpy(np.stack(rows, axis=1).astype(np.float32))


def station_features(xyz: np.ndarray) -> Tensor:
    pos = (xyz - [-97, 40, 500]) / [12, 10, 650]
    return torch.from_numpy(pos.astype(np.float32))


class Pool(nn.Module):
    """Project source codes through spatial kernels on a fixed station graph."""

    def __init__(
        self,
        source: np.ndarray,
        target: np.ndarray,
        radii: tuple[int, ...],
        channels: int,
        hidden: int,
        output: int,
    ) -> None:
        super().__init__()
        self.register_buffer("weights", stencil(source, target, radii), persistent=False)
        self.project = nn.Linear(channels, hidden, bias=False)
        self.mix = nn.Linear(hidden * 3 * len(radii), output)

    def forward(self, x: Tensor, q: Tensor | None = None) -> Tensor:
        weights = self.weights if q is None else self.weights.index_select(0, q)
        pooled = torch.matmul(weights.flatten(0, 1), self.project(x))
        return self.mix(pooled.reshape(x.size(0), len(weights), -1))


class Residual(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class Transport(nn.Module):
    """Flow-dependent attention with trainable relative position biases."""

    def __init__(self, hubs: np.ndarray, dim: int, dropout: float) -> None:
        super().__init__()
        offsets = difference(hubs, hubs)
        radius = np.array([200, 320, 540, 710, 1000, 1450], dtype=np.float32)
        delta = offsets[None] / radius[:, None, None, None]
        logw = -0.5 * (delta**2).sum(-1)
        self.register_buffer("logw", torch.from_numpy(logw), persistent=False)
        self.register_buffer("distance", torch.from_numpy(delta), persistent=False)
        self.shift = nn.Parameter(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [-0.5, 0.0],
                    [-0.7, 0.7],
                    [-0.8, -0.7],
                    [-1.0, 0.0],
                    [-1.0, 0.4],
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
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.update(x + self.out(context.transpose(1, 2).reshape(b, n, d)))


class Upstream(nn.Module):
    """Let each lead attend directly to the evolving upstream footprint.

    Smooth basis functions are centered every twelve hours through the final lead.
    Initial search directions and widths span local, meridional, and rapid
    eastward transport. Content-dependent attention learns which observations
    matter for this particular weather regime.
    """

    def __init__(
        self,
        coords: np.ndarray,
        hubs: np.ndarray,
        dropout: float,
        adaptive: bool = False,
    ) -> None:
        super().__init__()
        self.heads, self.knots, self.dim = 6, HORIZON // 12 + 1, 16
        hours = np.arange(self.knots)[:, None, None, None, None] * 12
        # Initial preferred upstream displacement per hour in km.
        path = np.array([[0, 0], [-17, 13], [-17, -13], [-5, -30], [-35, 0], [-55, 0]])
        radius = np.array([3.0, 7.0, 7.0, 11.0, 13.0, 22.0])
        width = 135 + radius[:, None, None, None] * hours
        delta = difference(hubs, coords)[None, None] - path[:, None, None, :] * hours
        bias = -0.5 * ((delta / width) ** 2).sum(-1)
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)), persistent=False)
        self.register_buffer("knots_h", torch.arange(self.knots) * 12.0, persistent=False)
        self.query = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 96))
        self.kv = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192, bias=False))
        self.phase = nn.Parameter(torch.randn(self.knots, self.heads, 1, self.dim) * 0.12)
        self.project = nn.Sequential(nn.Dropout(dropout), nn.Linear(96, 128))
        self.steer = None
        if adaptive:
            # Translating a Gaussian kernel changes log weights by a
            # dot product with source position plus a row constant. Fold
            # this into two attention channels and avoid a batch of masks.
            xy = (hubs[:, :2] - [-97.0, 40.0]) * [85.2, 111.2] / 800.0
            change = 2 * hours / (hours + 12) * (math.sqrt(self.dim) * 800 / width)
            self.register_buffer("xy", torch.tensor(xy, dtype=torch.float32), persistent=False)
            gain = change[..., 0].transpose(1, 0, 2, 3)
            self.register_buffer("gain", torch.tensor(gain, dtype=torch.float32), persistent=False)
            self.steer = nn.Sequential(
                nn.LayerNorm(160),
                nn.Linear(160, 64),
                nn.SiLU(),
                nn.Linear(64, self.heads * self.knots * 2),
            )
            nn.init.zeros_(self.steer[-1].weight)
            nn.init.zeros_(self.steer[-1].bias)

    def forward(self, code: Tensor, hubs: Tensor, leads: Tensor, ids: Tensor) -> Tensor:
        b, n = code.shape[:2]
        q = self.query(code).view(b, n, self.heads, self.dim).transpose(1, 2)
        q = (q[:, None] + self.phase).transpose(1, 2).flatten(2, 3)
        kv = self.kv(hubs).view(b, len(hubs[0]), 2, self.heads, self.dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.steer is not None:
            displacement = self.steer(code).view(b, n, self.heads, self.knots, 2).tanh()
            drift = displacement.permute(0, 2, 3, 1, 4) * self.gain
            q = torch.cat((q[..., :-2], drift.flatten(2, 3)), dim=-1)
            k = torch.cat((k[..., :-2], self.xy.expand(b, self.heads, -1, 2)), dim=-1)
        bias = self.bias.index_select(2, ids).transpose(0, 1).flatten(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attended = attended.transpose(1, 2).reshape(b, self.knots, n, 96)
        coeff = torch.softmax(-0.5 * ((leads.unsqueeze(-1) - self.knots_h) / 6.7).square(), dim=-1)
        values = (coeff @ self.project(attended).flatten(2)).view(b, leads.size(1), n, 128)
        return values


class Daylight(nn.Module):
    """Approximate local solar elevation and time to condition surface heating."""

    def __init__(self, coords: np.ndarray) -> None:
        super().__init__()
        angle = np.radians(coords[:, 0] + 90.0)
        lat = np.radians(coords[:, 1])
        geometry = np.stack((np.cos(angle), np.sin(angle), np.cos(lat), np.sin(lat)), axis=-1)
        self.register_buffer("geometry", torch.from_numpy(geometry), persistent=False)
        self.net = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 128))

    def forward(self, valid: Tensor, ids: Tensor) -> Tensor:
        a, b, c, d = self.geometry[ids].unbind(-1)
        y, z = valid[..., 1:2], valid[..., 2:3]
        x, w = valid[..., 5:6], valid[..., 6:7]
        declination = -0.409 * (0.985 * y - 0.172 * z)
        local = x * a - w * b
        tendency = w * a + x * b
        sun = c * declination.cos() * local + d * declination.sin()
        illumination = F.relu(sun)
        return self.net(
            torch.stack(
                (
                    sun,
                    illumination,
                    illumination.square(),
                    tendency,
                    illumination * tendency,
                ),
                dim=-1,
            )
        )


class Evolution(nn.Module):
    """Evolve the shared regional state in twelve-hour steps.

    One transition is reused through both days. Balloon forecasts provide
    supervision for the intermediate states even between surface sites.
    Smoothing in time lets both heads read a state at their own valid time.
    """

    def __init__(self, coords: np.ndarray, hubs: np.ndarray, n_upper: int, dropout: float) -> None:
        super().__init__()
        self.n_upper = n_upper
        self.register_buffer("knots", torch.arange(len(UPPER_STEPS) + 1) * 12.0, persistent=False)
        self.register_buffer("local", stencil(hubs, coords, (175,))[:, 0], persistent=False)
        self.clock = nn.Sequential(nn.Linear(N_COEF + 1, 64), nn.SiLU(), nn.Linear(64, 96))
        self.transition = Transport(hubs, 96, dropout)
        self.gate = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96), nn.Sigmoid())
        self.read = nn.LayerNorm(96)
        self.surface = nn.Linear(96, 128)
        self.upper = nn.Linear(96, 128)

    def forward(
        self, hubs: Tensor, hours: Tensor, lead: Tensor, aloft: Tensor, ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        # All future inputs here are deterministic calendar features.
        timing = self.clock(torch.cat((hours, self.knots[1:, None].expand(len(hubs), -1, -1) / 48), -1))
        state = hubs
        history = [state]
        for clock in timing.unbind(1):
            candidate = self.transition(state + clock[:, None])
            state = state + self.gate(state) * (candidate - state)
            history.append(state)
        series = self.read(torch.stack(history, 1))
        surface = self.local[ids] @ series[:, : HORIZON // 12 + 1]
        air = series[:, :, : self.n_upper]

        def interpolate(source: Tensor, requested: Tensor, width: float) -> Tensor:
            clock = (requested[..., None] - self.knots[: source.size(1)]) / width
            coeff = torch.softmax(-0.5 * clock.square(), -1)
            return (coeff @ source.flatten(2)).unflatten(-1, source.shape[2:])

        return self.surface(interpolate(surface, lead, 6.4)), self.upper(interpolate(air, aloft, 6.0))


class Decoder(nn.Module):
    """The weather state and smooth time features jointly condition each prediction."""

    def __init__(self, dim: int, hidden: int, outputs: int) -> None:
        super().__init__()
        self.codes = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden * 2))
        self.time = nn.Sequential(nn.Linear(N_COEF + 5, 64), nn.SiLU(), nn.Linear(64, hidden * 2))
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, outputs)
        )

    def forward(self, code: Tensor, valid: Tensor, lead: Tensor, extra: Tensor | None = None) -> Tensor:
        t = lead.float().unsqueeze(-1)
        f = torch.cat(
            [
                valid,
                t / 24,
                torch.log1p(t.clamp_min(0)) / 3,
                torch.exp(-t / 4),
                torch.exp(-t / 18),
                (t <= 0).float(),
            ],
            dim=-1,
        )
        scale, offset = self.time(f).unsqueeze(2).chunk(2, dim=-1)
        a, b = self.codes(code).unsqueeze(1).chunk(2, dim=-1)
        features = a + offset + b * scale
        return self.head(features if extra is None else features + extra)


class Batch(NamedTuple):
    surface: Tensor
    upper: Tensor
    past: Tensor
    future: Tensor
    leads: Tensor
    age: Tensor
    balloon_times: Tensor
    balloon_leads: Tensor
    evolution_times: Tensor


def batch(window: Window, lead: np.ndarray) -> Batch:
    """Construct calendar features independently of measured future weather."""
    age = window.age[:, None]
    h = window.hours[:, None]
    leads = np.broadcast_to(lead, (len(h), lead.shape[-1])).copy()
    aloft = UPPER_STEPS * 12 - age
    return Batch(
        *(
            torch.from_numpy(x)
            for x in (
                window.surface,
                window.upper,
                basis(h - LAGS),
                basis(h + leads),
                leads,
                age.astype(np.float32),
                basis(h + aloft),
                aloft,
                basis(h + 12 * UPPER_STEPS),
            )
        )
    )


class PlainsNet(nn.Module):
    def __init__(
        self,
        coords: np.ndarray,
        radios: np.ndarray,
        normals: np.ndarray,
        depth: int = 3,
        dropout: float = 0.05,
        upstream: bool = False,
        adaptive: bool = False,
        evolve: bool = False,
    ) -> None:
        super().__init__()
        self.depth, self.dropout = depth, dropout
        self.adaptive = adaptive
        lon, lat = np.meshgrid(np.arange(-106, -86, 2.5), np.arange(35, 46, 2))
        mesh = np.column_stack((lon.ravel(), lat.ravel(), np.full(lon.size, 400)))
        if NATIONAL:
            # Retain the observed launches as the first nodes. Add intermediate
            # nodes across the continent near reporting airports and far from
            # balloons. The graph does not depend on a foreign forecast grid.
            gx, gy = np.meshgrid(np.arange(-124, -66, 4), np.arange(25, 50, 3))
            candidates = np.column_stack((gx.ravel(), gy.ravel()))

            def nearest(src: np.ndarray) -> np.ndarray:
                delta = (candidates[:, None] - src[None, :, :2]) * [86, 111]
                return np.sqrt(np.sum(delta * delta, -1).min(1))

            loc = candidates[(nearest(coords) < 245) & (nearest(radios) > 130)]
            mesh = np.column_stack((loc, np.full(len(loc), 400)))
        hubs = np.vstack([radios, mesh]).astype(np.float32)
        self.n_raob = len(radios)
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
        changes = (len(LAGS) - 1) * 8 if adaptive else 0
        self.encode_s = nn.Sequential(
            nn.Linear(len(LAGS) * (NS + 8) + 3 + N_COEF + changes, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.encode_a = nn.Sequential(
            nn.Linear(len(UPPER_LAGS) * NA * 2 + 4 + N_COEF, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
        )
        self.near = Pool(coords, coords, (65, 145, 325), 64, 24, 80)
        self.air = Pool(radios, hubs, (300, 650), 96, 32, 64)
        self.low = Pool(coords, hubs, (155, 375), 64, 24, 64)
        self.regional = nn.Sequential(
            nn.Linear(64 + 64 + 3 + N_COEF + 1, 96),
            nn.SiLU(),
            *(Transport(hubs, 96, dropout) for _ in range(depth)),
        )
        self.to_surface = Pool(hubs, coords, (145, 375, 800), 96, 40, 128)
        self.combine = nn.Sequential(
            nn.Linear(64 + 80 + 128 + 7 + 3 + N_COEF, 160),
            nn.SiLU(),
            Residual(160, dropout),
            Residual(160, dropout),
        )
        self.surface_head = Decoder(160, 128, len(FIELDS))
        self.balloon_head = Decoder(192, 128, NA)
        self.upstream = Upstream(coords, hubs, dropout, adaptive) if upstream or adaptive else None
        self.daylight = Daylight(coords) if adaptive else None
        self.evolution = Evolution(coords, hubs, len(radios), dropout) if evolve else None
        # Initial event frequencies affect optimizer warmup only.
        with torch.no_grad():
            self.surface_head.head[-1].bias[8:] = torch.tensor(
                [2.0, 0.0, -3.0, 0.0, -4.0, -4.0, -3.0, -3.0, -3.0, -2.0]
            )

    def normal(self, times: Tensor, q: Tensor | None = None) -> Tensor:
        coef = self.normals if q is None else self.normals.index_select(0, q)
        return (times @ coef.flatten(0, 1).T).unflatten(-1, (coef.shape[0], 2))

    def inputs(self, data: Batch, q: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        s, a = data.surface, data.upper
        b = s.size(0)
        if self.training:
            # Simulate intermittent reports and incomplete operational soundings.
            s = s.masked_fill(torch.rand((b, 1, s.shape[2], 1), device=s.device) < 0.045, float("nan"))
            gap = torch.rand((b, a.shape[1], self.n_raob, 1, 1), device=a.device)
            a = a.masked_fill(gap < 0.12, float("nan"))
        anom = s[..., :2] - self.normal(data.past)
        raw = ((s - self.s0) / self.sd).clamp(-5, 5)
        flags = torch.isfinite(s[..., [0, 2, 6, 7, 8, 9]]).float()
        se = torch.cat((torch.nan_to_num(raw), torch.nan_to_num(anom / 12), flags), dim=-1)
        se = se.transpose(1, 2).flatten(2)
        if self.adaptive:
            # Distinguish frontal changes from the climatological daily
            # temperature cycle. Do not invent trends when a report is absent.
            values = torch.cat((anom / 6.0, raw[..., 2:5], raw[..., 6:8] * 3.0, raw[..., 9:10]), dim=-1)
            tendency = (values[:, :1] - values[:, 1:]).clamp(-5, 5).nan_to_num()
            se = torch.cat((se, tendency.transpose(1, 2).flatten(2)), dim=-1)
        now = data.past[:, 0:1, :]
        local = self.encode_s(
            torch.cat(
                [se, self.spos.expand(b, -1, -1), now.expand(-1, len(self.spos), -1)],
                dim=-1,
            )
        )
        up = ((a - self.a0) / self.ad).clamp(-5, 5)
        ue = torch.cat((torch.nan_to_num(up), torch.isfinite(up).float()), dim=-1)
        ue = ue.transpose(1, 2).flatten(2)
        synoptic = torch.cat((now, data.age[:, :, None] / 12), dim=2)
        sounding = self.encode_a(
            torch.cat(
                (
                    ue,
                    self.hpos[: self.n_raob].expand(b, -1, -1),
                    synoptic.expand(-1, self.n_raob, -1),
                ),
                dim=-1,
            )
        )
        hubs = self.regional(
            torch.cat(
                (
                    self.low(local),
                    self.air(sounding),
                    self.hpos.expand(b, -1, -1),
                    synoptic.expand(-1, len(self.hpos), -1),
                ),
                dim=-1,
            )
        )
        # The initial residual comes from this station when possible. For a
        # missing value use measured nearby anomalies, not a future report.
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
        return (
            code,
            base,
            torch.cat((hubs[:, : self.n_raob], sounding), -1),
            torch.nan_to_num(up[:, 0]),
            hubs,
        )

    def forward(self, data: Batch, q: Tensor) -> tuple[Tensor, Tensor]:
        code, base, aloft, profile, hubs = self.inputs(data, q)
        extra = self.upstream(code, hubs, data.leads, q) if self.upstream is not None else None
        if self.daylight is not None:
            extra = extra + self.daylight(data.future, q)
        evolving_air = None
        if self.evolution is not None:
            dynamic, evolving_air = self.evolution(
                hubs, data.evolution_times, data.leads, data.balloon_leads, q
            )
            extra = dynamic if extra is None else extra + dynamic
        raw = self.surface_head(code, data.future, data.leads, extra)
        h = data.leads.float()[:, :, None, None]
        quick = torch.exp(-h / 8)
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        td = self.normal(data.future, q) + base[:, None, :, :2] * slow + raw[..., :2] * growth * 12
        wind = self.s0[2:6] + base[:, None, :, 2:6] * quick + raw[..., 2:6] * growth * 10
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
        ua = self.balloon_head(aloft, data.balloon_times, data.balloon_leads, evolving_air)
        weight = torch.exp(-data.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + profile[:, None] * weight
        return surface, self.a0 + self.ad * prediction
