"""PlainsNet-v9: 100% observation-only CONUS + Arctic + NeuralAtmos-v3 + 10.5 km Nest backbone.

Upgrades `PlainsNet-v8` by pairing frozen `21 km` `NeuralAtmos-v3` (30 ch) with the
verified Wave 3 `10.5 km` nested CONUS child core `NeuralAtmos-v4-Nest` (17 residual ch:
`delta_16` + `nest_wet_logit - outer_wet_logit`, strictly zeroed outside the nest interior).

Total knot feature vector: `NA_V4_NEST_CHANNELS = 47` (`30` outer + `17` nest delta).
In live production, `NeuralAtmos-v3` runs ONCE to feed `v8`, `v9`, `QPF-NA3-v2`,
`Gust-NA3-v3`, and `NeuralAtmos-v4-Nest` simultaneously (zero duplicated outer rollout).

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .neural_atmos import sample_sites
from .neural_atmos_nest import (
    NEST_SCALE,
    NeuralAtmosNestAnalyzer,
    NeuralAtmosNestCore,
    NeuralAtmosNestGrid,
)
from .neural_atmos_v2 import NeuralAtmosV2Analyzer, NeuralAtmosV2Grid
from .neural_atmos_v3 import NeuralAtmosV3Core
from .network import Batch, PlainsNet, stencil
from .observations import LEVELS, UPPER
from .physics_priors import PhysicsPlainsNet
from .plains_v5 import (
    ArcticUpstreamV5Adapter,
    LIVE_ARCTIC_RAOBS,
    fill_surface_mslp_with_alt,
)
from .plains_v6 import _buoy_uv_ms, _merge_p, _precip_3h_log
from .plains_v7 import MPH_TO_MS, NeuralAtmosV2Adapter
from .plains_v8 import (
    KNOT_LEADS_V8,
    NA_V3_CHANNELS,
    NA_V3_SCALE,
    build_na_v3_inputs_from_arrays,
)
from .training import build

V9_VERSION = "plains-v9-arctic-na4nest-bf-1"
KNOT_LEADS_V9 = KNOT_LEADS_V8  # (0, 3, ..., 66), K=23
NEST_DELTA_CH = 17  # delta_16 + (nest_wet_logit - outer_wet_logit)
NA_V4_NEST_CHANNELS = NA_V3_CHANNELS + NEST_DELTA_CH  # 47
NA_V4_SCALE = np.concatenate(
    (np.asarray(NA_V3_SCALE, dtype=np.float32), np.asarray(NEST_SCALE, dtype=np.float32), np.array([4.0], dtype=np.float32))
).astype(np.float32)


class NeuralAtmosV4Adapter(NeuralAtmosV2Adapter):
    """Interpolates 47-channel `NeuralAtmos-v3 + 10.5 km Nest` knots to arbitrary leads."""

    def __init__(self, in_dim: int = NA_V4_NEST_CHANNELS, out_dim: int = 128, hidden: int = 112) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim, hidden=hidden)
        scale = NA_V4_SCALE[:in_dim] if in_dim <= len(NA_V4_SCALE) else np.ones(in_dim, dtype=np.float32)
        self.register_buffer("scale", torch.from_numpy(scale.astype(np.float32)))


def build_na_v4_nest_inputs_from_arrays(
    outer_an: NeuralAtmosV2Analyzer,
    nest_an: NeuralAtmosNestAnalyzer,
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
    refl_u8: np.ndarray | Tensor | None = None,
    atms_u8: np.ndarray | Tensor | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build `(s0_out, ctx_out, delta0_nest, nest_ctx)` from identical observation arrays."""
    s0_out, ctx_out = build_na_v3_inputs_from_arrays(
        outer_an,
        s0=s0, sm1=sm1, sm2=sm2, sm3=sm3, sm6=sm6,
        u0=u0, um1=um1, a0=a0, a3=a3, a6=a6, ar0=ar0, ar1=ar1,
        b0=b0, bm3=bm3, bm6=bm6,
        goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8,
        device=device,
    )
    dev = torch.device(device)

    def _to_t(arr: np.ndarray | None) -> Tensor | None:
        if arr is None:
            return None
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)

    p0 = _merge_p(s0[..., 6] + 1000.0, s0[..., 7] + 1000.0)
    pm3 = _merge_p(sm3[..., 6] + 1000.0, sm3[..., 7] + 1000.0)
    pm6 = _merge_p(sm6[..., 6] + 1000.0, sm6[..., 7] + 1000.0)
    t0 = s0[..., 0]
    tm3 = sm3[..., 0]
    td0 = s0[..., 1]
    u0_s = s0[..., 2] * MPH_TO_MS
    v0_s = s0[..., 3] * MPH_TO_MS
    wet0 = _precip_3h_log(s0[..., 8], sm1[..., 8], sm2[..., 8])

    bu0 = bv0 = b_p0 = b_pm3 = b_pm6 = b_t0 = b_td0 = None
    if b0 is not None:
        b_p0, b_t0, b_td0 = b0[..., 0], b0[..., 1], b0[..., 2]
        bu0, bv0 = _buoy_uv_ms(b0)
    if bm3 is not None:
        b_pm3 = bm3[..., 0]
    if bm6 is not None:
        b_pm6 = bm6[..., 0]

    delta0_nest, nest_ctx = nest_an.build_nest_inputs_torch(
        outer_state0=s0_out,
        outer_ctx=ctx_out,
        surf_mslp=_to_t(p0),
        surf_mslp_m3=_to_t(pm3),
        surf_mslp_m6=_to_t(pm6),
        surf_t_f=_to_t(t0),
        surf_t_m3_f=_to_t(tm3),
        surf_td_f=_to_t(td0),
        surf_u_ms=_to_t(u0_s),
        surf_v_ms=_to_t(v0_s),
        surf_wet3h=_to_t(wet0),
        buoy_mslp=_to_t(b_p0),
        buoy_mslp_m3=_to_t(b_pm3),
        buoy_mslp_m6=_to_t(b_pm6),
        buoy_t_c=_to_t(b_t0),
        buoy_td_c=_to_t(b_td0),
        buoy_u_ms=_to_t(bu0),
        buoy_v_ms=_to_t(bv0),
    )
    return s0_out, ctx_out, delta0_nest, nest_ctx


@torch.inference_mode()
def rollout_na_v4_nest_knots(
    na3_core: NeuralAtmosV3Core,
    nest_core: NeuralAtmosNestCore,
    s_cfg_q_out: dict[str, Tensor],
    r_cfg_out: dict[str, Tensor],
    s_cfg_q_nest: dict[str, Tensor],
    r_cfg_nest: dict[str, Tensor],
    s_in_mask: Tensor | np.ndarray,
    r_in_mask: Tensor | np.ndarray,
    s0_out: Tensor,
    ctx_out: Tensor,
    delta0_nest: Tensor,
    nest_ctx: Tensor,
    issue_hour: Tensor,
    knot_leads: Sequence[int] = KNOT_LEADS_V9,
    *,
    short_1h_until: int = 18,
    return_phys: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, np.ndarray]:
    """Run `NeuralAtmos-v3` ONCE + `NeuralAtmos-v4-Nest` ONCE and return 47-ch station knots.

    Channels `0:30`: outer `NeuralAtmos-v3` state + aux logits (`wet_logit`, `sat700_logit`).
    Channels `30:47`: `10.5 km` nest residuals (`delta_16` + `nest_wet_logit - outer_wet_logit`),
                      strictly zeroed outside `s_in_mask` / `r_in_mask`.
    """
    k_list = [int(h) for h in knot_leads]
    max_h = max(k_list)
    if max_h <= short_1h_until:
        outer_all = tuple(range(0, max_h + 1))
    else:
        outer_all = tuple(range(0, short_1h_until + 1)) + tuple(range(short_1h_until + 3, max_h + 1, 3))
    o_map = {h: i for i, h in enumerate(outer_all)}
    k_idx = [o_map[h] for h in k_list]

    outer_traj, outer_aux = na3_core(
        s0_out, ctx_out, issue_hour, outer_all, short_1h_until=int(short_1h_until), return_aux=True
    )
    outer_k = outer_traj[:, k_idx]
    owet_k = outer_aux["wet_logit"][:, k_idx]
    osat_k = outer_aux["sat700_logit"][:, k_idx]
    full_out = torch.cat((outer_k, owet_k, osat_k), dim=2)  # (B, K, 30, NYo, NXo)

    _, nest_aux = nest_core(
        delta0_nest, outer_traj, outer_all, nest_ctx, issue_hour, k_list,
        short_1h_until=int(short_1h_until), return_aux=True,
    )
    bsz, k_len = owet_k.shape[:2]
    owet_flat = owet_k.reshape(bsz * k_len, 1, outer_k.shape[-2], outer_k.shape[-1])
    owet_proj = nest_core._project_outer(owet_flat).reshape(
        bsz, k_len, 1, nest_ctx.shape[-2], nest_ctx.shape[-1]
    )
    dwet = nest_aux["wet_logit"] - owet_proj
    delta_17 = torch.cat((nest_aux["delta"], dwet), dim=2)  # (B, K, 17, NYn, NXn)

    sk_out = sample_sites(full_out, s_cfg_q_out).permute(0, 1, 3, 2).contiguous()
    rk_out = sample_sites(full_out, r_cfg_out).permute(0, 1, 3, 2).contiguous()
    sk_nest = sample_sites(delta_17, s_cfg_q_nest).permute(0, 1, 3, 2).contiguous()
    rk_nest = sample_sites(delta_17, r_cfg_nest).permute(0, 1, 3, 2).contiguous()

    sm = torch.as_tensor(s_in_mask, device=sk_nest.device, dtype=sk_nest.dtype).view(1, 1, -1, 1)
    rm = torch.as_tensor(r_in_mask, device=rk_nest.device, dtype=rk_nest.dtype).view(1, 1, -1, 1)
    sk = torch.cat((sk_out, sk_nest * sm), dim=-1)
    rk = torch.cat((rk_out, rk_nest * rm), dim=-1)

    if return_phys:
        from .refl_gen_v2 import extract_atmos_v2_physics

        phys = np.stack(
            [
                extract_atmos_v2_physics(
                    na3_core, outer_k[:, ki], ctx_out, owet_k[:, ki], osat_k[:, ki]
                )[0].cpu().numpy().astype(np.float16)
                for ki in range(k_len)
            ],
            axis=0,
        )
        return sk, rk, phys
    return sk, rk


class PlainsNetV9(nn.Module):
    """100% obs-only `PlainsNet-v9` backbone conditioned on `NeuralAtmos-v3 + 10.5 km Nest`."""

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
        self.na_surf = NeuralAtmosV4Adapter(in_dim=NA_V4_NEST_CHANNELS, out_dim=128, hidden=112)
        self.na_air = NeuralAtmosV4Adapter(in_dim=NA_V4_NEST_CHANNELS, out_dim=128, hidden=112)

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


def load_neural_atmos_nest_core(
    path: Path,
    device: str | torch.device = "cpu",
    *,
    outer_grid: NeuralAtmosV2Grid | None = None,
) -> tuple[NeuralAtmosNestCore, dict]:
    """Load frozen `NeuralAtmos-v4-Nest` checkpoint preserving `widths` and `grid`."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    widths = tuple(int(w) for w in obj.get("widths", (48, 64, 96, 128)))
    g_cfg = obj.get("grid")
    if isinstance(g_cfg, dict):
        grid = NeuralAtmosNestGrid(
            nx=int(g_cfg["nx"]),
            ny=int(g_cfg["ny"]),
            dx_m=float(g_cfg["dx_m"]),
            dy_m=float(g_cfg["dy_m"]),
        )
    else:
        grid = NeuralAtmosNestGrid()
    model = NeuralAtmosNestCore(grid=grid, outer_grid=outer_grid or NeuralAtmosV2Grid(), widths=widths)
    model.load_state_dict(obj["state"], strict=True)
    meta = {k: obj[k] for k in ("version", "step", "params", "obj", "widths", "grid", "outer_ckpt") if k in obj}
    return model.to(device).eval().requires_grad_(False), meta


def save_v9_checkpoint(model: PlainsNetV9, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V9_VERSION,
            "bias_free": True,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v9_checkpoint(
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
) -> tuple[PlainsNetV9, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V9_VERSION:
        raise ValueError(f"Unexpected v9 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = PlainsNetV9(
        base, coords, radios, mslp_normals, alt_a, alt_b,
        arctic_surf_coords, arctic_raob_coords,
        buoy_dropout=0.0, na_dropout=0.0, raob_drop=0.0, full_arctic_drop=0.0,
    )
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta


__all__ = [
    "KNOT_LEADS_V9",
    "LIVE_ARCTIC_RAOBS",
    "NA_V4_NEST_CHANNELS",
    "NA_V4_SCALE",
    "NEST_DELTA_CH",
    "NeuralAtmosV4Adapter",
    "PlainsNetV9",
    "V9_VERSION",
    "build_na_v4_nest_inputs_from_arrays",
    "load_neural_atmos_nest_core",
    "load_v9_checkpoint",
    "rollout_na_v4_nest_knots",
    "save_v9_checkpoint",
]
