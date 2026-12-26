"""PlainsNet-v5: End-to-end 100% observation-only CONUS + Arctic + NeuralQGCore-v2 backbone.

Bakes all four verified observation-only upgrades directly into a fresh 11-year
(2014-2024) `PhysicsPlainsNet` backbone from step 0:
  1. Altimeter-enriched surface pressure (`mslp` NaNs filled with strictly
     2014-2024 calibrated `alt_adj`, lifting US F00 coverage ~64% -> ~95%)
     without mutating the caller's `Batch.surface`.
  2. Seasonal+diurnal station MSLP normal anchor (`mslp_normals.npy`, fit in
     float64 on 2014-2024) replacing `PlainsNet`'s hardcoded flat `1015 hPa`
     relaxation directly inside the backbone.
  3. Native `ArcticUpstreamV5Adapter` (105 AK/YT/NT/NU/QC surface stations +
     25 Arctic RAOBs -> both surface `extra` and upper-air `evolving_air`),
     trained with per-station RAOB dropout (`p=0.45`) and full-Arctic dropout
     (`p=0.10`) for full calibration to live real-time feed availability.
  4. Frozen `NeuralQGCore-v2` (`112x72` Arctic+Pacific grid, `2.8078 hPa` MSLP /
     `34.86 m` Z500) 3-hourly dynamical trajectories fed to both surface and
     upper-air decoders via `NeuralQGMSLPAdapter`.

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs are used anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mslp_specialist import (
    ARCTIC_RAOB_DIM,
    ARCTIC_SURF_DIM,
    NeuralQGMSLPAdapter,
)
from .network import Batch, PlainsNet, stencil
from .observations import LEVELS, UPPER
from .physics_priors import PhysicsPlainsNet
from .training import build

V5_VERSION = "plains-v5-arctic-nqg-bf-1"
KNOT_LEADS_V5 = tuple(range(0, 67, 3))  # K=23 (0..66h) for causal 6h-cached training shifts!
LIVE_ARCTIC_RAOBS = ("CYBK", "CYCB", "CYEV", "CYRB", "CYVQ", "CYXY", "PADQ", "PANC")


def fill_surface_mslp_with_alt(
    surface: Tensor, alt_a: Tensor, alt_b: Tensor
) -> Tensor:
    """Return a non-mutated copy of `surface` with NaN channel 6 filled from calibrated altimeter."""
    mslp = surface[..., 6]
    alt = surface[..., 7]
    tf = surface[..., 0]
    t_norm = ((tf - 55.0) / 30.0).nan_to_num(0.0)
    alt_adj = alt + alt_a[None, None, :] + alt_b[None, None, :] * t_norm
    filled = torch.where(torch.isfinite(mslp), mslp, alt_adj)
    out = surface.clone()
    out[..., 6] = filled
    return out


class ArcticUpstreamV5Adapter(nn.Module):
    """Pools 105 Arctic surface + 25 Arctic RAOB stations onto BOTH surface and upper-air heads.

    Applies per-station RAOB dropout (`raob_drop=0.45`) and full-Arctic dropout
    (`full_drop=0.10`) during training so live real-time feeds (~78/105 surface,
    ~8/25 High-Arctic BUFR+IEM RAOBs) achieve full verified skill and degrade
    gracefully on fetch timeouts.
    """

    def __init__(
        self,
        surf_coords: np.ndarray,
        raob_coords: np.ndarray,
        arctic_surf_coords: np.ndarray,
        arctic_raob_coords: np.ndarray,
        *,
        out_dim: int = 128,
        hidden: int = 64,
        raob_drop: float = 0.45,
        full_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.raob_drop = float(raob_drop)
        self.full_drop = float(full_drop)
        self.as_enc = nn.Sequential(
            nn.Linear(ARCTIC_SURF_DIM, 32), nn.LayerNorm(32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
        )
        self.ar_enc = nn.Sequential(
            nn.Linear(ARCTIC_RAOB_DIM, 32), nn.LayerNorm(32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
        )
        w_as = stencil(arctic_surf_coords, surf_coords, (800, 1800, 3200))
        w_ar = stencil(arctic_raob_coords, surf_coords, (1000, 2200, 3600))
        w_air_s = stencil(arctic_surf_coords, raob_coords, (900, 2000, 3400))
        w_air_r = stencil(arctic_raob_coords, raob_coords, (900, 2000, 3400))
        self.register_buffer("w_as", w_as)
        self.register_buffer("w_ar", w_ar)
        self.register_buffer("w_air_s", w_air_s)
        self.register_buffer("w_air_r", w_air_r)

        in_s = 32 * (w_as.size(1) + w_ar.size(1))
        in_a = 32 * (w_air_s.size(1) + w_air_r.size(1))
        self.surf_proj = nn.Sequential(nn.Linear(in_s, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.surf_head = nn.Sequential(
            nn.Linear(hidden + 4, hidden), nn.SiLU(), nn.Linear(hidden, out_dim)
        )
        self.air_proj = nn.Sequential(nn.Linear(in_a, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.air_head = nn.Sequential(
            nn.Linear(hidden + 4, hidden), nn.SiLU(), nn.Linear(hidden, out_dim)
        )
        nn.init.zeros_(self.surf_head[-1].weight)
        nn.init.zeros_(self.surf_head[-1].bias)
        nn.init.zeros_(self.air_head[-1].weight)
        nn.init.zeros_(self.air_head[-1].bias)

    @staticmethod
    def _lead_feats(leads: Tensor, n_nodes: int) -> Tensor:
        lt = leads.float()
        return torch.stack((
            lt / 60.0,
            torch.log1p(lt.clamp_min(0.0)) / 4.0,
            torch.exp(-lt / 12.0),
            torch.exp(-lt / 36.0),
        ), dim=-1).unsqueeze(2).expand(leads.size(0), leads.size(1), n_nodes, 4)

    def forward(
        self,
        arctic_surf_x: Tensor | None,
        arctic_raob_x: Tensor | None,
        leads: Tensor,
        balloon_leads: Tensor,
        q: Tensor,
    ) -> tuple[Tensor, Tensor]:
        bsz = leads.size(0)
        n_q = q.numel()
        n_r = self.w_air_r.size(0)
        out_dim = self.surf_head[-1].out_features
        if arctic_surf_x is None or arctic_raob_x is None:
            dev = leads.device
            return (
                torch.zeros(bsz, leads.size(1), n_q, out_dim, device=dev),
                torch.zeros(bsz, balloon_leads.size(1), n_r, out_dim, device=dev),
            )
        as_x = arctic_surf_x
        ar_x = arctic_raob_x
        if self.training:
            if self.raob_drop > 0.0:
                keep_r = (torch.rand(bsz, ar_x.size(1), 1, device=ar_x.device) >= self.raob_drop).float()
                ar_x = ar_x * keep_r
            if self.full_drop > 0.0:
                keep_b = (torch.rand(bsz, 1, 1, device=as_x.device) >= self.full_drop).float()
                as_x = as_x * keep_b
                ar_x = ar_x * keep_b

        hs = self.as_enc(as_x)
        hr = self.ar_enc(ar_x)

        ps = torch.einsum("qks,bsc->bqkc", self.w_as.index_select(0, q), hs).flatten(2)
        pr = torch.einsum("qks,bsc->bqkc", self.w_ar.index_select(0, q), hr).flatten(2)
        s_ctx = self.surf_proj(torch.cat((ps, pr), dim=-1))
        s_e = s_ctx.unsqueeze(1).expand(bsz, leads.size(1), n_q, s_ctx.size(-1))
        s_out = self.surf_head(torch.cat((s_e, self._lead_feats(leads, n_q)), dim=-1))

        pas = torch.einsum("qks,bsc->bqkc", self.w_air_s, hs).flatten(2)
        par = torch.einsum("qks,bsc->bqkc", self.w_air_r, hr).flatten(2)
        a_ctx = self.air_proj(torch.cat((pas, par), dim=-1))
        a_e = a_ctx.unsqueeze(1).expand(bsz, balloon_leads.size(1), n_r, a_ctx.size(-1))
        a_out = self.air_head(torch.cat((a_e, self._lead_feats(balloon_leads, n_r)), dim=-1))
        return s_out, a_out


class PlainsNetV5(nn.Module):
    """End-to-end 100% obs-only PlainsNet-v5 backbone with Arctic + altimeter + seasonal MSLP + NQG-v2."""

    def __init__(
        self,
        base: PlainsNet,
        coords: np.ndarray,
        radios: np.ndarray,
        mslp_normals: np.ndarray,
        alt_a: np.ndarray,
        alt_b: np.ndarray,
        arctic_surf_coords: np.ndarray,
        arctic_raob_coords: np.ndarray,
        *,
        buoy_dropout: float = 0.15,
        nqg_dropout: float = 0.10,
        raob_drop: float = 0.45,
        full_arctic_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.nqg_dropout = float(nqg_dropout)
        self.phys_net = PhysicsPlainsNet(base, coords, radios, buoy_dropout=buoy_dropout, bias_free=True)
        self.register_buffer("mslp_normals", torch.from_numpy(mslp_normals.astype(np.float32)))
        self.register_buffer("alt_a", torch.from_numpy(alt_a.astype(np.float32)))
        self.register_buffer("alt_b", torch.from_numpy(alt_b.astype(np.float32)))
        self.register_buffer("p0_fill_w", stencil(coords, coords, (150,))[:, 0, :])
        self.arctic_adapter = ArcticUpstreamV5Adapter(
            coords, radios, arctic_surf_coords, arctic_raob_coords,
            out_dim=128, hidden=64, raob_drop=raob_drop, full_drop=full_arctic_drop,
        )
        self.nqg_surf = NeuralQGMSLPAdapter(out_dim=128, hidden=96)
        self.nqg_air = NeuralQGMSLPAdapter(out_dim=128, hidden=96)

    def forward(
        self,
        data: Batch,
        buoy_seq: Tensor,
        q: Tensor,
        nqg_surf_knots: Tensor | None = None,
        nqg_raob_knots: Tensor | None = None,
        *,
        arctic_surf_x: Tensor | None = None,
        arctic_raob_x: Tensor | None = None,
        nqg_lead_offset: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # 1. Altimeter-enriched surface pressure without mutating caller Batch.surface!
        surf_filled = fill_surface_mslp_with_alt(data.surface, self.alt_a, self.alt_b)
        data_f = data._replace(surface=surf_filled)

        b_net = self.phys_net.graft.base
        code, base, aloft, profile, hubs = b_net.inputs(data_f, q)
        extra = b_net.upstream(code, hubs, data_f.leads, q) if b_net.upstream is not None else None
        if b_net.daylight is not None:
            extra = extra + b_net.daylight(data_f.future, q)
        evolving_air = None
        if b_net.evolution is not None:
            dynamic, evolving_air = b_net.evolution(
                hubs, data_f.evolution_times, data_f.leads, data_f.balloon_leads, q
            )
            extra = dynamic if extra is None else extra + dynamic

        buoy_surf, buoy_air = self.phys_net.graft.adapter(
            hubs, buoy_seq, data_f.leads, data_f.balloon_leads, q
        )
        extra = buoy_surf if extra is None else extra + buoy_surf
        evolving_air = buoy_air if evolving_air is None else evolving_air + buoy_air

        extra = extra + self.phys_net.physics(surf_filled, data_f.leads, q)

        # 2. Native Arctic upstream surface + RAOB guidance (with live-calibrated dropout in train)
        arc_s, arc_a = self.arctic_adapter(
            arctic_surf_x, arctic_raob_x, data_f.leads, data_f.balloon_leads, q
        )
        extra = extra + arc_s
        evolving_air = arc_a if evolving_air is None else evolving_air + arc_a

        # 3. Frozen NeuralQGCore-v2 3-hourly dynamical trajectories (optional causal shift for cached training)
        if nqg_surf_knots is not None and nqg_raob_knots is not None:
            s_leads = data_f.leads if nqg_lead_offset is None else data_f.leads + nqg_lead_offset[:, None]
            a_leads = data_f.balloon_leads if nqg_lead_offset is None else data_f.balloon_leads + nqg_lead_offset[:, None]
            ns = self.nqg_surf(nqg_surf_knots, s_leads)
            na = self.nqg_air(nqg_raob_knots, a_leads)
            if self.training and self.nqg_dropout > 0.0:
                keep = (torch.rand(data_f.leads.size(0), 1, 1, 1, device=ns.device) >= self.nqg_dropout).float()
                ns = ns * keep
                na = na * keep
            extra = extra + ns
            evolving_air = na if evolving_air is None else evolving_air + na

        # 4. Seasonal+diurnal station MSLP normal anchor directly inside backbone!
        raw = b_net.surface_head(code, data_f.future, data_f.leads, extra)
        h = data_f.leads.float()[:, :, None, None]
        quick = torch.exp(-h / 8)
        slow = torch.exp(-h / 42)
        growth = torch.sqrt(h / (h + 10) + 0.035)
        td = b_net.normal(data_f.future, q) + base[:, None, :, :2] * slow + raw[..., :2] * growth * 12
        wind = b_net.s0[2:6] + base[:, None, :, 2:6] * quick + raw[..., 2:6] * growth * 10

        mn_q = self.mslp_normals.index_select(0, q)
        p_clim_fut = torch.einsum("blc,qc->blq", data_f.future, mn_q)
        p_clim_all0 = torch.einsum("bc,sc->bs", data_f.past[:, 0], self.mslp_normals)
        p0_raw = surf_filled[:, 0, :, 6]
        ok_p0 = torch.isfinite(p0_raw)
        p_raw_a = p0_raw - p_clim_all0
        ok_f = ok_p0.float()
        fill_num = torch.einsum("qs,bs->bq", self.p0_fill_w, p_raw_a.nan_to_num(0.0) * ok_f)
        fill_den = torch.einsum("qs,bs->bq", self.p0_fill_w, ok_f).clamp_min(1e-4)
        p0_anom_q = torch.where(ok_p0, p_raw_a, fill_num / fill_den).index_select(1, q)
        p = p_clim_fut.unsqueeze(-1) + p0_anom_q[:, None, :, None] * slow + raw[..., 6:7] * growth * 9

        sky = raw[..., 7:8].sigmoid() * 100
        vis = raw[..., 8:9].sigmoid() * 10
        spread = growth * F.softplus(raw[..., 9:10]) * 10 + 0.35
        prob = raw[..., 10:11].sigmoid()
        amount = 0.01 + 0.075 * F.softplus(raw[..., 11:12])
        surface = torch.cat((td, wind, p, sky, vis, spread, prob, amount, raw[..., 12:].sigmoid()), dim=-1)

        ua = b_net.balloon_head(aloft, data_f.balloon_times, data_f.balloon_leads, evolving_air)
        weight = torch.exp(-data_f.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + profile[:, None] * weight
        return surface, b_net.a0 + b_net.ad * prediction


def save_v5_checkpoint(model: PlainsNetV5, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V5_VERSION,
            "bias_free": True,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v5_checkpoint(
    path: Path,
    normals: np.ndarray,
    coords: np.ndarray,
    radios: np.ndarray,
    mslp_normals: np.ndarray,
    alt_a: np.ndarray,
    alt_b: np.ndarray,
    arctic_surf_coords: np.ndarray,
    arctic_raob_coords: np.ndarray,
    device: str | torch.device = "cpu",
) -> tuple[PlainsNetV5, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V5_VERSION:
        raise ValueError(f"Unexpected v5 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = PlainsNetV5(
        base, coords, radios, mslp_normals, alt_a, alt_b,
        arctic_surf_coords, arctic_raob_coords,
        buoy_dropout=0.0, nqg_dropout=0.0, raob_drop=0.0, full_arctic_drop=0.0,
    )
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta
