"""PlainsNet-v7: 100% observation-only CONUS + Arctic + NeuralAtmos-v2 (21 km + GOES) backbone.

Upgrades `PlainsNet-v6` by replacing `NeuralAtmos-v1`'s 22-channel 42 km rollout
with `NeuralAtmos-v2`'s 30-channel 21 km multi-sensor rollout (27 prognostic
state channels across Surface + 925 + 850 + 700 + 500 + 250 hPa + `wet_logit` +
`sat700_logit` for RH>=85/90%, conditioned on raw GOES-East/West C08/C09/C10/C12/C13/C15).

All verified `v5`/`v6` upgrades remain intact:
  1. Altimeter-enriched surface pressure (`fill_surface_mslp_with_alt`).
  2. Seasonal+diurnal station MSLP normal anchor (`mslp_normals.npy`).
  3. Native `ArcticUpstreamV5Adapter` (`raob_drop=0.45`, `full_drop=0.10`).
  4. `PhysicsPlainsNet` (`bias_free=True`, `buoy_dropout=0.15`).
  5. Frozen `NeuralAtmos-v2` 3-hourly trajectories with `na_dropout=0.10`.

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .neural_atmos_v2 import (
    NeuralAtmosV2Analyzer,
    NeuralAtmosV2Core,
    NeuralAtmosV2Grid,
    STATE_V2_SCALE,
    sample_sites,
)
from .network import Batch, PlainsNet, stencil
from .observations import LEVELS, UPPER
from .physics_priors import PhysicsPlainsNet
from .plains_v5 import (
    ArcticUpstreamV5Adapter,
    KNOT_LEADS_V5,
    LIVE_ARCTIC_RAOBS,
    fill_surface_mslp_with_alt,
)
from .plains_v6 import NeuralAtmosAdapter, _buoy_uv_ms, _merge_p, _precip_3h_log
from .training import build

MPH_TO_MS = 0.44704

V7_VERSION = "plains-v7-arctic-na2-bf-1"
KNOT_LEADS_V7 = KNOT_LEADS_V5  # (0, 3, ..., 66), K=23
NA_V2_STATE_CH = 27
NA_V2_AUX_CH = 3  # wet_logit (1) + sat700_logit (2: RH>=85%, RH>=90%)
NA_V2_CHANNELS = NA_V2_STATE_CH + NA_V2_AUX_CH

NA_V2_SCALE = np.concatenate((
    STATE_V2_SCALE.astype(np.float32),
    np.array([3.0, 3.0, 3.0], dtype=np.float32),
))

IDX_925 = LEVELS.index(925)
IDX_850 = LEVELS.index(850)
IDX_700 = LEVELS.index(700)
IDX_500 = LEVELS.index(500)
IDX_250 = LEVELS.index(250)


def build_na_v2_inputs_from_arrays(
    analyzer: NeuralAtmosV2Analyzer,
    *,
    s0: np.ndarray,
    sm1: np.ndarray,
    sm2: np.ndarray,
    sm3: np.ndarray,
    sm6: np.ndarray,
    u0: np.ndarray,
    um1: np.ndarray,
    a0: np.ndarray,
    a3: np.ndarray,
    a6: np.ndarray,
    ar0: np.ndarray,
    ar1: np.ndarray,
    b0: np.ndarray | None = None,
    bm3: np.ndarray | None = None,
    bm6: np.ndarray | None = None,
    goes_u8: np.ndarray | Tensor | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Build (state0 [B,27,NY,NX], ctx [B,30,NY,NX]) for NeuralAtmos-v2 from obs arrays."""
    dev = torch.device(device)
    bsz = s0.shape[0]
    n_ar = ar0.shape[1]
    nan_ar = np.full((bsz, n_ar), np.nan, dtype=np.float32)

    def _to_t(arr: np.ndarray | None) -> Tensor | None:
        if arr is None:
            return None
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)

    p0 = np.concatenate((_merge_p(s0[..., 6] + 1000.0, s0[..., 7] + 1000.0), _merge_p(a0[..., 0], a0[..., 1])), axis=1)
    pm3 = np.concatenate((_merge_p(sm3[..., 6] + 1000.0, sm3[..., 7] + 1000.0), _merge_p(a3[..., 0], a3[..., 1])), axis=1)
    pm6 = np.concatenate((_merge_p(sm6[..., 6] + 1000.0, sm6[..., 7] + 1000.0), _merge_p(a6[..., 0], a6[..., 1])), axis=1)
    t0 = np.concatenate((s0[..., 0], a0[..., 2]), axis=1)
    tm3 = np.concatenate((sm3[..., 0], a3[..., 2]), axis=1)
    td0 = np.concatenate((s0[..., 1], a0[..., 3]), axis=1)
    u0_s = np.concatenate((s0[..., 2] * MPH_TO_MS, a0[..., 4] * MPH_TO_MS), axis=1)
    v0_s = np.concatenate((s0[..., 3] * MPH_TO_MS, a0[..., 5] * MPH_TO_MS), axis=1)
    wet_c = _precip_3h_log(s0[..., 8], sm1[..., 8], sm2[..., 8])
    wet0 = np.concatenate((wet_c, np.full((bsz, a0.shape[1]), np.nan, dtype=np.float32)), axis=1)

    bu0 = bv0 = b_p0 = b_pm3 = b_pm6 = b_t0 = b_td0 = None
    if b0 is not None:
        b_p0, b_t0, b_td0 = b0[..., 0], b0[..., 1], b0[..., 2]
        bu0, bv0 = _buoy_uv_ms(b0)
    if bm3 is not None:
        b_pm3 = bm3[..., 0]
    if bm6 is not None:
        b_pm6 = bm6[..., 0]

    goes_t: Tensor | None = None
    if goes_u8 is not None:
        if isinstance(goes_u8, Tensor):
            goes_t = goes_u8.to(device=dev)
        else:
            goes_t = torch.from_numpy(np.ascontiguousarray(goes_u8, dtype=np.uint8)).to(dev)

    return analyzer.build_inputs_torch(
        surf_mslp=_to_t(p0),
        surf_mslp_m3=_to_t(pm3),
        surf_mslp_m6=_to_t(pm6),
        surf_t_f=_to_t(t0),
        surf_t_m3_f=_to_t(tm3),
        surf_td_f=_to_t(td0),
        surf_u_ms=_to_t(u0_s),
        surf_v_ms=_to_t(v0_s),
        surf_wet3h=_to_t(wet0),
        raob_z925=_to_t(np.concatenate((u0[..., IDX_925, 4], nan_ar), axis=1)),
        raob_t925_c=_to_t(np.concatenate((u0[..., IDX_925, 0], nan_ar), axis=1)),
        raob_td925_c=_to_t(np.concatenate((u0[..., IDX_925, 1], nan_ar), axis=1)),
        raob_u925_kt=_to_t(np.concatenate((u0[..., IDX_925, 2], nan_ar), axis=1)),
        raob_v925_kt=_to_t(np.concatenate((u0[..., IDX_925, 3], nan_ar), axis=1)),
        raob_z850=_to_t(np.concatenate((u0[..., IDX_850, 4], ar0[..., 1, 0]), axis=1)),
        raob_z850_m12=_to_t(np.concatenate((um1[..., IDX_850, 4], ar1[..., 1, 0]), axis=1)),
        raob_t850_c=_to_t(np.concatenate((u0[..., IDX_850, 0], nan_ar), axis=1)),
        raob_td850_c=_to_t(np.concatenate((u0[..., IDX_850, 1], nan_ar), axis=1)),
        raob_u850_kt=_to_t(np.concatenate((u0[..., IDX_850, 2], ar0[..., 1, 1]), axis=1)),
        raob_v850_kt=_to_t(np.concatenate((u0[..., IDX_850, 3], ar0[..., 1, 2]), axis=1)),
        raob_z700=_to_t(np.concatenate((u0[..., IDX_700, 4], nan_ar), axis=1)),
        raob_z700_m12=_to_t(np.concatenate((um1[..., IDX_700, 4], nan_ar), axis=1)),
        raob_t700_c=_to_t(np.concatenate((u0[..., IDX_700, 0], nan_ar), axis=1)),
        raob_td700_c=_to_t(np.concatenate((u0[..., IDX_700, 1], nan_ar), axis=1)),
        raob_u700_kt=_to_t(np.concatenate((u0[..., IDX_700, 2], nan_ar), axis=1)),
        raob_v700_kt=_to_t(np.concatenate((u0[..., IDX_700, 3], nan_ar), axis=1)),
        raob_z500=_to_t(np.concatenate((u0[..., IDX_500, 4], ar0[..., 0, 0]), axis=1)),
        raob_z500_m12=_to_t(np.concatenate((um1[..., IDX_500, 4], ar1[..., 0, 0]), axis=1)),
        raob_u500_kt=_to_t(np.concatenate((u0[..., IDX_500, 2], ar0[..., 0, 1]), axis=1)),
        raob_v500_kt=_to_t(np.concatenate((u0[..., IDX_500, 3], ar0[..., 0, 2]), axis=1)),
        raob_z250=_to_t(np.concatenate((u0[..., IDX_250, 4], nan_ar), axis=1)),
        raob_z250_m12=_to_t(np.concatenate((um1[..., IDX_250, 4], nan_ar), axis=1)),
        raob_u250_kt=_to_t(np.concatenate((u0[..., IDX_250, 2], nan_ar), axis=1)),
        raob_v250_kt=_to_t(np.concatenate((u0[..., IDX_250, 3], nan_ar), axis=1)),
        buoy_mslp=_to_t(b_p0),
        buoy_mslp_m3=_to_t(b_pm3),
        buoy_mslp_m6=_to_t(b_pm6),
        buoy_t_c=_to_t(b_t0),
        buoy_td_c=_to_t(b_td0),
        buoy_u_ms=_to_t(bu0),
        buoy_v_ms=_to_t(bv0),
        goes_u8=goes_t,
    )


@torch.inference_mode()
def rollout_na_v2_knots(
    na_core: NeuralAtmosV2Core,
    s_cfg_q: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    s0: Tensor,
    ctx: Tensor,
    issue_hour: Tensor,
    knot_leads: Sequence[int] = KNOT_LEADS_V7,
    *,
    return_phys: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, np.ndarray]:
    """Run NeuralAtmos-v2 rollout and sample 30 channels at surface and RAOB stations.

    Returns (sk [B, K, N_q, 30], rk [B, K, N_r, 30]), plus `(K, 14, NY, NX)` float16
    3D physics fields when `return_phys=True`.
    """
    traj, aux = na_core(s0, ctx, issue_hour, knot_leads, return_aux=True)
    full = torch.cat((traj, aux["wet_logit"], aux["sat700_logit"]), dim=2)  # (B, K, 30, NY, NX)
    sk = sample_sites(full, s_cfg_q).permute(0, 1, 3, 2).contiguous()
    rk = sample_sites(full, r_cfg).permute(0, 1, 3, 2).contiguous()
    if return_phys:
        from .refl_gen_v2 import extract_atmos_v2_physics

        phys = np.stack(
            [
                extract_atmos_v2_physics(
                    na_core, traj[:, ki], ctx, aux["wet_logit"][:, ki], aux["sat700_logit"][:, ki]
                )[0].cpu().numpy().astype(np.float16)
                for ki in range(len(knot_leads))
            ],
            axis=0,
        )
        return sk, rk, phys
    return sk, rk


class NeuralAtmosV2Adapter(NeuralAtmosAdapter):
    """Interpolates 30-channel 3-hourly NeuralAtmos-v2 station trajectories to arbitrary leads."""

    def __init__(self, in_dim: int = NA_V2_CHANNELS, out_dim: int = 128, hidden: int = 96) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim, hidden=hidden)
        scale = NA_V2_SCALE[:in_dim] if in_dim <= len(NA_V2_SCALE) else np.ones(in_dim, dtype=np.float32)
        self.register_buffer("scale", torch.from_numpy(scale.astype(np.float32)))


class PlainsNetV7(nn.Module):
    """100% obs-only PlainsNet-v7 backbone with Arctic + altimeter + MSLP normals + NeuralAtmos-v2."""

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
        na_dropout: float = 0.10,
        raob_drop: float = 0.45,
        full_arctic_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.na_dropout = float(na_dropout)
        self.phys_net = PhysicsPlainsNet(base, coords, radios, buoy_dropout=buoy_dropout, bias_free=True)
        self.register_buffer("mslp_normals", torch.from_numpy(mslp_normals.astype(np.float32)))
        self.register_buffer("alt_a", torch.from_numpy(alt_a.astype(np.float32)))
        self.register_buffer("alt_b", torch.from_numpy(alt_b.astype(np.float32)))
        self.register_buffer("p0_fill_w", stencil(coords, coords, (150,))[:, 0, :])
        self.arctic_adapter = ArcticUpstreamV5Adapter(
            coords, radios, arctic_surf_coords, arctic_raob_coords,
            out_dim=128, hidden=64, raob_drop=raob_drop, full_drop=full_arctic_drop,
        )
        self.na_surf = NeuralAtmosV2Adapter(in_dim=NA_V2_CHANNELS, out_dim=128, hidden=96)
        self.na_air = NeuralAtmosV2Adapter(in_dim=NA_V2_CHANNELS, out_dim=128, hidden=96)

    def forward(
        self,
        data: Batch,
        buoy_seq: Tensor,
        q: Tensor,
        na_surf_knots: Tensor | None = None,
        na_raob_knots: Tensor | None = None,
        *,
        arctic_surf_x: Tensor | None = None,
        arctic_raob_x: Tensor | None = None,
        na_lead_offset: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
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

        arc_s, arc_a = self.arctic_adapter(
            arctic_surf_x, arctic_raob_x, data_f.leads, data_f.balloon_leads, q
        )
        extra = extra + arc_s
        evolving_air = arc_a if evolving_air is None else evolving_air + arc_a

        if na_surf_knots is not None and na_raob_knots is not None:
            s_leads = data_f.leads if na_lead_offset is None else data_f.leads + na_lead_offset[:, None]
            a_leads = data_f.balloon_leads if na_lead_offset is None else data_f.balloon_leads + na_lead_offset[:, None]
            ns = self.na_surf(na_surf_knots, s_leads)
            na = self.na_air(na_raob_knots, a_leads)
            if self.training and self.na_dropout > 0.0:
                keep = (torch.rand(data_f.leads.size(0), 1, 1, 1, device=ns.device) >= self.na_dropout).float()
                ns = ns * keep
                na = na * keep
            extra = extra + ns
            evolving_air = na if evolving_air is None else evolving_air + na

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


def load_neural_atmos_v2_core(
    path: Path,
    device: str | torch.device = "cpu",
) -> tuple[NeuralAtmosV2Core, dict]:
    """Load frozen NeuralAtmos-v2 checkpoint preserving widths and optional grid spec."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    widths = tuple(int(w) for w in obj.get("widths", (48, 80, 128, 160)))
    g_cfg = obj.get("grid")
    if isinstance(g_cfg, dict):
        grid = NeuralAtmosV2Grid(
            nx=int(g_cfg["nx"]),
            ny=int(g_cfg["ny"]),
            dx_m=float(g_cfg["dx_m"]),
            dy_m=float(g_cfg["dy_m"]),
        )
    else:
        grid = NeuralAtmosV2Grid()
    model = NeuralAtmosV2Core(grid=grid, widths=widths)
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), {
        k: obj[k] for k in ("step", "params", "obj", "arctic_signature", "widths", "grid") if k in obj
    }


def save_v7_checkpoint(model: PlainsNetV7, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V7_VERSION,
            "bias_free": True,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v7_checkpoint(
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
) -> tuple[PlainsNetV7, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V7_VERSION:
        raise ValueError(f"Unexpected v7 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = PlainsNetV7(
        base, coords, radios, mslp_normals, alt_a, alt_b,
        arctic_surf_coords, arctic_raob_coords,
        buoy_dropout=0.0, na_dropout=0.0, raob_drop=0.0, full_arctic_drop=0.0,
    )
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta


__all__ = [
    "KNOT_LEADS_V7",
    "LIVE_ARCTIC_RAOBS",
    "NA_V2_CHANNELS",
    "NA_V2_SCALE",
    "NeuralAtmosV2Adapter",
    "PlainsNetV7",
    "V7_VERSION",
    "build_na_v2_inputs_from_arrays",
    "load_neural_atmos_v2_core",
    "load_v7_checkpoint",
    "rollout_na_v2_knots",
    "save_v7_checkpoint",
]
