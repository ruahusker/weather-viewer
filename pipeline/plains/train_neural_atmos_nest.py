"""Train & strictly verify Wave 3 Track 3A: 10.5 km nested CONUS `NeuralAtmos-v4-Nest`.

Drives `NeuralAtmosNestCore` (448x256, 10.5 km, coupled lower-troposphere residual
dynamics with 12-cell cosine lateral boundary sponge) on top of frozen 21 km
`NeuralAtmos-v3` (`best_ema.pt`).

Strict chronology:
  - Train: 2019-2024 (6-hourly cycles)
  - Dev:   2025 (12-hourly; checkpoint selection on interior CONUS stations)
  - Test:  2026 (untouched; head-to-head vs frozen `NeuralAtmos-v3` on identical
           interior CONUS stations & exact same cycles!)

100% observation-only. Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .atlantic_buoys import STATIONS as ATLANTIC_BUOY_STATIONS, available_years as atlantic_buoy_years
from .buoys import STATIONS as BUOY_STATIONS
from .neural_atmos import (
    KT_TO_MS,
    T2M_OFF,
    T850_OFF,
    TD2M_OFF,
    TD850_OFF,
    magnus_rh,
    sample_sites,
)
from .neural_atmos_nest import (
    NEST_VERSION,
    NeuralAtmosNestAnalyzer,
    NeuralAtmosNestCore,
    NeuralAtmosNestGrid,
)
from .neural_atmos_v2 import NeuralAtmosV2Analyzer, NeuralAtmosV2Grid, T925_OFF, TD925_OFF
from .neural_atmos_v3 import NeuralAtmosV3Core
from .records import coordinates, target_ids
from .train_neural_atmos import _auc_binary, _buoy_uv_ms, _build_station_pairs, _precip_3h
from .train_neural_atmos_v3 import ATMS_DIR, F00_REFL_DIR, GOES_DIR, _load_split_ram_v3, _assemble_batch_v3

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "wave3_nest_20261231"
OUTER_CKPT_DEFAULT = ROOT / "training" / "neural_atmos_v3_mA_20261229" / "best_ema.pt"

OUTER_ALL_LEADS = tuple(list(range(0, 19)) + list(range(21, 61, 3)))
EVAL_LEADS_NEST = (1, 2, 3, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60)

NEST_LOSS_WEIGHTS = {
    "mslp": 2.00,
    "t2": 1.60,
    "td2": 1.25,
    "w10": 0.90,
    "wet_st": 0.40,
    "z9": 0.35,
    "t9": 0.30,
    "td9": 0.30,
    "uv9": 0.25,
    "z8": 0.55,
    "t8": 0.45,
    "td8": 0.45,
    "uv8": 0.35,
    "grad": 0.55,
    "wet_bce": 0.75,
    "sat_bce": 0.45,
    "delta_reg": 0.02,
}


def _masked_l1(pred: Tensor, tgt: Tensor, scale: float) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return pred.sum() * 0.0
    return torch.abs(pred[ok] - tgt[ok]).mean() / scale


def _masked_bce(logits: Tensor, tgt: Tensor) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[ok], tgt[ok])


def _grad_l1(pred: Tensor, tgt: Tensor, pi: Tensor, pj: Tensor, scale: float) -> Tensor:
    dp = pred[..., pi] - pred[..., pj]
    dt = tgt[..., pi] - tgt[..., pj]
    ok = torch.isfinite(dt)
    if not ok.any():
        return pred.sum() * 0.0
    return torch.abs(dp[ok] - dt[ok]).mean() / scale


def _build_nest_batch(
    split: dict,
    hb: np.ndarray,
    outer_an: NeuralAtmosV2Analyzer,
    nest_an: NeuralAtmosNestAnalyzer,
    outer_model: NeuralAtmosV3Core,
    leads: tuple[int, ...],
    device: torch.device,
    *,
    sat_drop: float = 0.0,
    refl_drop: float = 0.0,
    atms_drop: float = 0.0,
    arctic_raob_drop: float = 0.0,
    rng: np.random.Generator | None = None,
):
    s0_out, ctx_out, ih, tg = _assemble_batch_v3(
        split, hb, outer_an, leads, device,
        arctic_raob_drop=arctic_raob_drop,
        sat_drop=sat_drop, refl_drop=refl_drop, atms_drop=atms_drop,
        rng=rng,
    )
    max_h = max(leads)
    need_outer = tuple(h for h in OUTER_ALL_LEADS if h <= max_h)
    with torch.no_grad():
        outer_traj = outer_model(s0_out, ctx_out, ih, need_outer, short_1h_until=18, return_aux=False)

    s_hr = int(split["s_hr"])
    surf = split["surf"]
    buoy, b_first = split["buoy"], int(split["buoy_first"])
    idx0 = hb - s_hr
    b0_i = hb - b_first - 1
    bsz = len(hb)

    def _to_t(arr: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

    def _bslice(off: int) -> np.ndarray:
        bi = b0_i - off
        ok = (bi >= 0) & (bi < len(buoy))
        out = np.full((bsz, buoy.shape[1], 5), np.nan, dtype=np.float32)
        if ok.any():
            out[ok] = buoy[bi[ok]]
        return out

    b0, bm3, bm6 = _bslice(0), _bslice(3), _bslice(6)
    bu0, bv0 = _buoy_uv_ms(b0)
    pr0 = _precip_3h(surf, idx0)
    wet0 = np.where(np.isfinite(pr0), np.log1p(np.maximum(pr0, 0.0) * 10.0), np.nan).astype(np.float32)

    delta0, nest_ctx = nest_an.build_nest_inputs_torch(
        outer_state0=s0_out,
        outer_ctx=ctx_out,
        surf_mslp=_to_t(surf[idx0, :, 1]),
        surf_mslp_m3=_to_t(surf[idx0 - 3, :, 1]),
        surf_mslp_m6=_to_t(surf[idx0 - 6, :, 1]),
        surf_t_f=_to_t(surf[idx0, :, 2]),
        surf_t_m3_f=_to_t(surf[idx0 - 3, :, 2]),
        surf_td_f=_to_t(surf[idx0, :, 3]),
        surf_u_ms=_to_t(surf[idx0, :, 4]),
        surf_v_ms=_to_t(surf[idx0, :, 5]),
        surf_wet3h=_to_t(wet0),
        buoy_mslp=_to_t(b0[:, :, 0]),
        buoy_mslp_m3=_to_t(bm3[:, :, 0]),
        buoy_mslp_m6=_to_t(bm6[:, :, 0]),
        buoy_t_c=_to_t(b0[:, :, 1]),
        buoy_td_c=_to_t(b0[:, :, 2]),
        buoy_u_ms=_to_t(bu0),
        buoy_v_ms=_to_t(bv0),
    )
    return delta0, outer_traj, need_outer, nest_ctx, ih, tg


def _compute_nest_loss(
    out: Tensor,
    aux: dict[str, Tensor],
    tg: dict[str, np.ndarray],
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    s_mask: np.ndarray,
    r_mask: np.ndarray,
    bg_r_t: tuple[Tensor, Tensor, Tensor],
    pi_t: Tensor,
    pj_t: Tensor,
    device: torch.device,
) -> tuple[Tensor, dict[str, float]]:
    w = NEST_LOSS_WEIGHTS
    z9_bg, z8_bg, _ = bg_r_t
    ps = sample_sites(out[:, :, :6], s_cfg)
    pr = sample_sites(out[:, :, 6:16], r_cfg)
    wl = sample_sites(aux["wet_logit"], s_cfg).squeeze(2)
    sl = sample_sites(aux["sat850_logit"], r_cfg).squeeze(2)

    def _to(a: np.ndarray, mask: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(a[..., mask] if a.ndim == 3 else a[:, :, mask])).to(device)

    mslp_t = _to(tg["mslp_a"], s_mask)
    t2_t, td2_t = _to(tg["t2m_a"], s_mask), _to(tg["td2m_a"], s_mask)
    u10_t, v10_t = _to(tg["u10_ms"], s_mask), _to(tg["v10_ms"], s_mask)
    wet_l_t, wet_b_t = _to(tg["wet_log"], s_mask), _to(tg["wet_bin"], s_mask)
    up_t = torch.from_numpy(np.ascontiguousarray(tg["up_t"][:, :, r_mask])).to(device)

    terms = {
        "mslp": _masked_l1(ps[:, :, 0], mslp_t, 4.0),
        "t2": _masked_l1(ps[:, :, 1], t2_t, 4.0),
        "td2": _masked_l1(ps[:, :, 2], td2_t, 4.5),
        "w10": 0.5 * (_masked_l1(ps[:, :, 3], u10_t, 4.0) + _masked_l1(ps[:, :, 4], v10_t, 4.0)),
        "wet_st": _masked_l1(ps[:, :, 5], wet_l_t, 1.0),
        "z9": _masked_l1(pr[:, :, 0], up_t[..., 0, 4] - z9_bg[None, None], 28.0),
        "t9": _masked_l1(pr[:, :, 1], up_t[..., 0, 0] - T925_OFF, 4.0),
        "td9": _masked_l1(pr[:, :, 2], up_t[..., 0, 1] - TD925_OFF, 5.5),
        "uv9": 0.5 * (_masked_l1(pr[:, :, 3], up_t[..., 0, 2] * KT_TO_MS, 6.5) + _masked_l1(pr[:, :, 4], up_t[..., 0, 3] * KT_TO_MS, 6.5)),
        "z8": _masked_l1(pr[:, :, 5], up_t[..., 1, 4] - z8_bg[None, None], 30.0),
        "t8": _masked_l1(pr[:, :, 6], up_t[..., 1, 0] - T850_OFF, 4.0),
        "td8": _masked_l1(pr[:, :, 7], up_t[..., 1, 1] - TD850_OFF, 6.0),
        "uv8": 0.5 * (_masked_l1(pr[:, :, 8], up_t[..., 1, 2] * KT_TO_MS, 7.0) + _masked_l1(pr[:, :, 9], up_t[..., 1, 3] * KT_TO_MS, 7.0)),
        "grad": (
            _grad_l1(ps[:, :, 0], mslp_t, pi_t, pj_t, 2.5)
            + _grad_l1(ps[:, :, 1], t2_t, pi_t, pj_t, 3.0)
            + _grad_l1(ps[:, :, 2], td2_t, pi_t, pj_t, 3.5)
        ) / 3.0,
        "wet_bce": _masked_bce(wl, wet_b_t),
    }
    rh850 = magnus_rh(up_t[..., 1, 0], up_t[..., 1, 1])
    ok_rh = torch.isfinite(up_t[..., 1, 0]) & torch.isfinite(up_t[..., 1, 1])
    y85 = torch.where(ok_rh, (rh850 >= 0.85).float(), torch.full_like(rh850, float("nan")))
    terms["sat_bce"] = _masked_bce(sl, y85)
    # Mild L2 penalty so nest departs from outer NeuralAtmos-v3 only where 10.5 km helps
    terms["delta_reg"] = (aux["delta"] ** 2).mean() / 16.0

    total = sum(w[k] * v for k, v in terms.items())
    parts = {
        "mslp": float(terms["mslp"].item() * 4.0),
        "t2_f": float(terms["t2"].item() * 4.0 * 1.8),
        "td2_f": float(terms["td2"].item() * 4.5 * 1.8),
        "w10": float(terms["w10"].item() * 4.0),
        "wet_bce": float(terms["wet_bce"].item()),
        "d_rms": float(torch.sqrt((aux["delta"] ** 2).mean()).item()),
    }
    return total, parts


@torch.inference_mode()
def evaluate_nest_h2h(
    nest_model: NeuralAtmosNestCore,
    outer_model: NeuralAtmosV3Core,
    split: dict,
    outer_an: NeuralAtmosV2Analyzer,
    nest_an: NeuralAtmosNestAnalyzer,
    s_cfg_n: dict[str, Tensor],
    r_cfg_n: dict[str, Tensor],
    s_cfg_o: dict[str, Tensor],
    r_cfg_o: dict[str, Tensor],
    s_mask: np.ndarray,
    r_mask: np.ndarray,
    bg_r: tuple[np.ndarray, np.ndarray, np.ndarray],
    pairs_in: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 2,
    max_cycles: int | None = None,
) -> dict:
    """Head-to-head evaluation on interior CONUS stations: 10.5 km nest vs frozen 21 km v3."""
    nest_model.eval()
    outer_model.eval()
    z9_bg, z8_bg, _ = bg_r
    pi, pj = pairs_in
    issues = split["issues"]
    if max_cycles and len(issues) > max_cycles:
        sel = np.linspace(0, len(issues) - 1, int(max_cycles), dtype=np.int64)
        issues = issues[sel]
    n_l = len(EVAL_LEADS_NEST)
    fields = ("mslp_hpa", "temp_f", "dew_f", "wind10_ms", "z925_m", "t925_c", "td925_c", "z850_m", "t850_c", "td850_c")

    res = {}
    for tag in ("nest_10km", "outer_21km"):
        res[tag] = {
            "sums": {f: np.zeros(n_l, np.float64) for f in fields},
            "cnts": {f: np.zeros(n_l, np.int64) for f in fields},
            "g_pred": np.zeros(n_l, np.float64),
            "g_obs": np.zeros(n_l, np.float64),
        }
    wet_y, wet_p = [], []

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        delta0, outer_traj, outer_leads, nest_ctx, ih, tg = _build_nest_batch(
            split, hb, outer_an, nest_an, outer_model, EVAL_LEADS_NEST, device,
        )
        out_n, aux_n = nest_model(delta0, outer_traj, outer_leads, nest_ctx, ih, EVAL_LEADS_NEST, short_1h_until=18, return_aux=True)
        o_map = {int(h): idx for idx, h in enumerate(outer_leads)}
        out_o = torch.stack([outer_traj[:, o_map[h], :16] for h in EVAL_LEADS_NEST], dim=1)

        ps_n = sample_sites(out_n[:, :, :6], s_cfg_n).cpu().numpy()
        pr_n = sample_sites(out_n[:, :, 6:16], r_cfg_n).cpu().numpy()
        ps_o = sample_sites(out_o[:, :, :6], s_cfg_o).cpu().numpy()
        pr_o = sample_sites(out_o[:, :, 6:16], r_cfg_o).cpu().numpy()
        wl = torch.sigmoid(sample_sites(aux_n["wet_logit"], s_cfg_n)).squeeze(2).cpu().numpy()

        mslp_o = tg["mslp_a"][:, :, s_mask]
        t2_o = tg["t2m_a"][:, :, s_mask] * 1.8
        td2_o = tg["td2m_a"][:, :, s_mask] * 1.8
        w10_o = np.hypot(tg["u10_ms"][:, :, s_mask], tg["v10_ms"][:, :, s_mask])
        up_t = tg["up_t"][:, :, r_mask]

        for tag, ps, pr in (("nest_10km", ps_n, pr_n), ("outer_21km", ps_o, pr_o)):
            d = res[tag]

            def _add(k: str, p_a: np.ndarray, o_a: np.ndarray):
                for li in range(n_l):
                    ok = np.isfinite(o_a[:, li]) & np.isfinite(p_a[:, li])
                    if ok.any():
                        d["sums"][k][li] += float(np.abs(p_a[:, li][ok] - o_a[:, li][ok]).sum())
                        d["cnts"][k][li] += int(ok.sum())

            _add("mslp_hpa", ps[:, :, 0], mslp_o)
            _add("temp_f", ps[:, :, 1] * 1.8, t2_o)
            _add("dew_f", ps[:, :, 2] * 1.8, td2_o)
            _add("wind10_ms", np.hypot(ps[:, :, 3], ps[:, :, 4]), w10_o)
            _add("z925_m", pr[:, :, 0], up_t[..., 0, 4] - z9_bg[None, None])
            _add("t925_c", pr[:, :, 1], up_t[..., 0, 0] - T925_OFF)
            _add("td925_c", pr[:, :, 2], up_t[..., 0, 1] - TD925_OFF)
            _add("z850_m", pr[:, :, 5], up_t[..., 1, 4] - z8_bg[None, None])
            _add("t850_c", pr[:, :, 6], up_t[..., 1, 0] - T850_OFF)
            _add("td850_c", pr[:, :, 7], up_t[..., 1, 1] - TD850_OFF)
            for li in range(n_l):
                dp = ps[:, li, 0, pi] - ps[:, li, 0, pj]
                do = mslp_o[:, li, pi] - mslp_o[:, li, pj]
                ok = np.isfinite(dp) & np.isfinite(do)
                if ok.any():
                    d["g_pred"][li] += float(np.abs(dp[ok]).sum())
                    d["g_obs"][li] += float(np.abs(do[ok]).sum())

        wb = tg["wet_bin"][:, :, s_mask]
        for li in range(n_l):
            ok_w = np.isfinite(wb[:, li])
            if ok_w.any() and EVAL_LEADS_NEST[li] >= 12 and (i // batch_size) % 3 == 0:
                wet_y.append(wb[:, li][ok_w][::8])
                wet_p.append(wl[:, li][ok_w][::8])

    f12 = [i for i, ld in enumerate(EVAL_LEADS_NEST) if ld >= 12]
    f01_06 = [i for i, ld in enumerate(EVAL_LEADS_NEST) if ld <= 6]

    def _summarize(tag: str) -> dict:
        d = res[tag]
        out = {
            f"{f}_f12_60": round(float(d["sums"][f][f12].sum() / max(1, d["cnts"][f][f12].sum())), 4)
            for f in fields if d["cnts"][f][f12].sum() > 0
        }
        for f in ("mslp_hpa", "temp_f", "dew_f", "wind10_ms"):
            if d["cnts"][f][f01_06].sum() > 0:
                out[f"{f}_f01_06"] = round(float(d["sums"][f][f01_06].sum() / d["cnts"][f][f01_06].sum()), 4)
        if d["g_obs"][f12].sum() > 0:
            out["grad_mslp_ratio_f12_60"] = round(float(d["g_pred"][f12].sum() / d["g_obs"][f12].sum()), 4)
        return out

    s_n = _summarize("nest_10km")
    s_o = _summarize("outer_21km")
    if wet_y:
        wy, wp = np.concatenate(wet_y), np.concatenate(wet_p)
        pb = float(wy.mean())
        bm = float(((wp - wy) ** 2).mean())
        s_n["wet3h_auc_f12_60"] = round(_auc_binary(wy, wp) or 0.0, 4)
        s_n["wet3h_brier_skill_f12_60"] = round(1.0 - bm / max(pb * (1.0 - pb), 1e-8), 4)
    delta = {k: round(s_n[k] - s_o[k], 4) for k in s_o if k in s_n}
    return {
        "cycles": int(len(issues)),
        "interior_surf_stations": int(s_mask.sum()),
        "interior_raob_stations": int(r_mask.sum()),
        "nest_10km": s_n,
        "outer_21km": s_o,
        "delta_nest_minus_outer": delta,
    }


def _update_ema(ema: NeuralAtmosNestCore, model: NeuralAtmosNestCore, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "all", "verify"), required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--outer-ckpt", type=Path, default=OUTER_CKPT_DEFAULT)
    ap.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    ap.add_argument("--refl-dir", type=Path, default=F00_REFL_DIR)
    ap.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    ap.add_argument("--widths", type=int, nargs=4, default=[48, 64, 96, 128])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--steps-a", type=int, default=1200)
    ap.add_argument("--steps-b", type=int, default=1000)
    ap.add_argument("--steps-c", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--dev-eval-max", type=int, default=240)
    ap.add_argument("--train-start-year", type=int, default=2019)
    ap.add_argument("--train-stride-h", type=int, default=6)
    ap.add_argument("--seed", type=int, default=40101)
    ap.add_argument("--ckpt", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()

    if not args.outer_ckpt.is_file():
        raise FileNotFoundError(f"Missing frozen outer NeuralAtmos-v3 checkpoint: {args.outer_ckpt}")

    sites = catalog()
    a_meta = arctic.load_stations()
    q_ids = target_ids(sites["surface"])
    s_conus = coordinates(sites["surface"])[q_ids][:, :2]
    r_conus = coordinates(sites["balloons"])[:, :2]
    s_arctic = np.array([[s["lon"], s["lat"]] for s in a_meta["surface"]], dtype=np.float32)
    r_arctic = np.array([[r["lon"], r["lat"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)
    use_atl = bool(atlantic_buoy_years())
    if use_atl:
        b_atl = np.array([[lon, lat] for lat, lon in ATLANTIC_BUOY_STATIONS.values()], dtype=np.float32)
        b_coords = np.concatenate((b_coords, b_atl), axis=0)

    outer_grid = NeuralAtmosV2Grid()
    nest_grid = NeuralAtmosNestGrid()
    topo = ROOT / "topography.tif"
    topo_p = topo if topo.is_file() else None

    outer_an = NeuralAtmosV2Analyzer(
        np.concatenate((s_conus, s_arctic), axis=0),
        np.concatenate((r_conus, r_arctic), axis=0),
        buoy_lonlat=b_coords, grid=outer_grid, topo_path=topo_p,
    )
    nest_an = NeuralAtmosNestAnalyzer(
        s_conus, buoy_lonlat=b_coords, grid=nest_grid, outer_grid=outer_grid, topo_path=topo_p,
    )

    s_mask = nest_an.interior_mask(s_conus)
    r_mask = nest_an.interior_mask(r_conus)
    s_in = s_conus[s_mask]
    r_in = r_conus[r_mask]
    LOG.info("Interior CONUS stations in 10.5 km nest: surf=%d/%d, raob=%d/%d, buoys=%d",
             int(s_mask.sum()), len(s_conus), int(r_mask.sum()), len(r_conus), len(b_coords))

    s_cfg_n = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(s_in).items()}
    r_cfg_n = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(r_in).items()}
    s_cfg_o = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(s_in).items()}
    r_cfg_o = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(r_in).items()}
    bg_r = nest_grid.background_heights(r_in[:, 1])
    bg_r_t = tuple(torch.from_numpy(x).to(device) for x in bg_r)
    pairs_in = _build_station_pairs(s_in)
    pi_t, pj_t = torch.from_numpy(pairs_in[0]).to(device), torch.from_numpy(pairs_in[1]).to(device)

    ck_o = torch.load(args.outer_ckpt, map_location=device, weights_only=False)
    o_widths = tuple(ck_o.get("widths", (64, 96, 128, 160, 192)))
    outer_model = NeuralAtmosV3Core(grid=outer_grid, widths=o_widths, use_checkpoint=False).to(device)
    outer_model.load_state_dict(ck_o["state"])
    outer_model.eval()
    for p in outer_model.parameters():
        p.requires_grad_(False)
    LOG.info("Loaded frozen outer NeuralAtmos-v3 from %s (widths=%s, step=%s)", args.outer_ckpt, o_widths, ck_o.get("step"))

    nest_model = NeuralAtmosNestCore(
        grid=nest_grid, outer_grid=outer_grid, widths=tuple(args.widths), use_checkpoint=False,
    ).to(device)
    n_params = sum(p.numel() for p in nest_model.parameters())
    LOG.info("%s stage=%s device=%s grid=%dx%d widths=%s params=%d",
             NEST_VERSION, args.stage, device, nest_grid.nx, nest_grid.ny, tuple(args.widths), n_params)

    if args.stage == "verify":
        ckpt_path = args.ckpt or (out_dir / "best_ema.pt")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        nest_model.load_state_dict(ck["state"])
        te = _load_split_ram_v3(
            2026, 2027, q_ids, stride_h=12,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            use_atlantic_buoys=use_atl,
        )
        rep = evaluate_nest_h2h(
            nest_model, outer_model, te, outer_an, nest_an,
            s_cfg_n, r_cfg_n, s_cfg_o, r_cfg_o, s_mask, r_mask, bg_r, pairs_in, device,
            batch_size=args.batch,
        )
        (out_dir / "eval_2026.json").write_text(json.dumps(rep, indent=2) + "\n")
        LOG.info("TEST 2026 NEST:  %s", rep["nest_10km"])
        LOG.info("TEST 2026 OUTER: %s", rep["outer_21km"])
        LOG.info("TEST 2026 DELTA: %s", rep["delta_nest_minus_outer"])
        return

    if args.stage == "smoke":
        tr = _load_split_ram_v3(
            2024, 2025, q_ids, stride_h=24,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            use_atlantic_buoys=use_atl,
        )
        opt = torch.optim.AdamW(nest_model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        rng = np.random.default_rng(args.seed)
        t0 = time.monotonic()
        # Check step-0 zero-init parity with delta0=0 first
        hb0 = tr["issues"][:2]
        d0, o_traj, o_leads, n_ctx, ih, _ = _build_nest_batch(tr, hb0, outer_an, nest_an, outer_model, (1, 3, 6), device)
        nest_model.eval()
        with torch.no_grad():
            z_out = nest_model(torch.zeros_like(d0), o_traj, o_leads, n_ctx, ih, (1, 3, 6), short_1h_until=18)
            o_map = {int(h): i for i, h in enumerate(o_leads)}
            ref_p = nest_an.project_outer(o_traj[:, o_map[6], :16])
            max_diff = float((z_out[:, 2] - ref_p).abs().max().item())
        LOG.info("SMOKE zero-init parity max|nest-outer_proj| at F06 = %.3e (before td<=t clip)", max_diff)

        nest_model.train()
        for step, leads, use_ck in ((1, (1, 2, 3, 6, 12, 18), False), (2, (1, 3, 6, 12, 18, 24, 36, 48), True)):
            nest_model.use_checkpoint = use_ck
            hb = rng.choice(tr["issues"], size=min(args.batch, len(tr["issues"])), replace=False)
            ts = time.monotonic()
            d0, o_traj, o_leads, n_ctx, ih, tg = _build_nest_batch(
                tr, hb, outer_an, nest_an, outer_model, leads, device,
                arctic_raob_drop=0.35, sat_drop=0.15, refl_drop=0.15, atms_drop=0.20, rng=rng,
            )
            opt.zero_grad(set_to_none=True)
            out, aux = nest_model(d0, o_traj, o_leads, n_ctx, ih, leads, short_1h_until=18, return_aux=True)
            loss, parts = _compute_nest_loss(out, aux, tg, s_cfg_n, r_cfg_n, s_mask, r_mask, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite nest smoke loss step {step}: {parts}")
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(nest_model.parameters(), 1.0).item())
            opt.step()
            LOG.info("SMOKE nest step %d/2 maxF=%d ckpt=%s loss=%.4f gnorm=%.3f %s (step=%.2fs total=%.2fs)",
                     step, leads[-1], use_ck, float(loss.item()), gnorm, parts, time.monotonic() - ts, time.monotonic() - t0)
        rep = evaluate_nest_h2h(
            nest_model, outer_model, tr, outer_an, nest_an,
            s_cfg_n, r_cfg_n, s_cfg_o, r_cfg_o, s_mask, r_mask, bg_r, pairs_in, device,
            batch_size=min(args.batch, 2), max_cycles=4,
        )
        LOG.info("SMOKE 4-cycle eval delta: %s", rep["delta_nest_minus_outer"])
        return

    # Full training: Stage A (F00-F18 1h) -> Stage B (F00-F48 1h/3h) -> Stage C (F00-F60 1h/3h)
    tr = _load_split_ram_v3(
        args.train_start_year, 2025, q_ids, stride_h=args.train_stride_h,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        use_atlantic_buoys=use_atl,
    )
    dv = _load_split_ram_v3(
        2025, 2026, q_ids, stride_h=12,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        use_atlantic_buoys=use_atl,
    )
    ema = copy.deepcopy(nest_model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    stages = (
        ("A", args.steps_a, 1.5e-3, (1, 2, 3, 6, 9, 12, 15, 18), False),
        ("B", args.steps_b, 8.0e-4, (1, 3, 6, 12, 18, 24, 36, 48), True),
        ("C", args.steps_c, 4.0e-4, (1, 3, 6, 12, 18, 24, 36, 48, 60), True),
    )
    rng = np.random.default_rng(args.seed)
    t0 = last_t = time.monotonic()
    best_obj = best_ema_obj = float("inf")
    g_step = 0
    total_steps = sum(s[1] for s in stages)

    for sname, n_steps, lr, leads_cur, use_ck in stages:
        nest_model.use_checkpoint = use_ck
        opt = torch.optim.AdamW(nest_model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)
        LOG.info("Starting Nest Stage %s: %d steps lr=%.1e maxF=%d ckpt=%s batch=%dx%d",
                 sname, n_steps, lr, leads_cur[-1], use_ck, args.batch, args.accum)
        for _ in range(1, n_steps + 1):
            g_step += 1
            nest_model.train()
            opt.zero_grad(set_to_none=True)
            tot_loss = 0.0
            parts = {}
            ok_step = True
            for _ in range(args.accum):
                hb = rng.choice(tr["issues"], size=args.batch, replace=False)
                d0, o_traj, o_leads, n_ctx, ih, tg = _build_nest_batch(
                    tr, hb, outer_an, nest_an, outer_model, leads_cur, device,
                    arctic_raob_drop=0.45, sat_drop=0.20, refl_drop=0.20, atms_drop=0.25, rng=rng,
                )
                out, aux = nest_model(d0, o_traj, o_leads, n_ctx, ih, leads_cur, short_1h_until=18, return_aux=True)
                loss, parts = _compute_nest_loss(out, aux, tg, s_cfg_n, r_cfg_n, s_mask, r_mask, bg_r_t, pi_t, pj_t, device)
                if not torch.isfinite(loss):
                    ok_step = False
                    break
                (loss / float(args.accum)).backward()
                tot_loss += float(loss.item()) / float(args.accum)
            if not ok_step:
                LOG.warning("Skipping non-finite nest step %d", g_step)
                continue
            torch.nn.utils.clip_grad_norm_(nest_model.parameters(), 1.0)
            opt.step()
            sched.step()
            _update_ema(ema, nest_model, decay=0.995 if g_step > 200 else 0.96)

            if g_step in (1, 50) or g_step % 150 == 0 or g_step == total_steps:
                LOG.info("nest[%s] step %d/%d maxF=%d loss=%.4f mslp=%.2f t2=%.2f td2=%.2f w10=%.2f wet=%.3f d_rms=%.3f elapsed=%.1fs",
                         sname, g_step, total_steps, leads_cur[-1], tot_loss,
                         parts.get("mslp", 0), parts.get("t2_f", 0), parts.get("td2_f", 0),
                         parts.get("w10", 0), parts.get("wet_bce", 0), parts.get("d_rms", 0), time.monotonic() - t0)
                now_t = time.monotonic()
                thermal_backoff(now_t - last_t)
                last_t = now_t

            if g_step % args.eval_every == 0 or g_step == total_steps:
                stage_end = (g_step in (args.steps_a, args.steps_a + args.steps_b, total_steps))
                eval_targets = (("raw", nest_model, False), ("ema", ema, True)) if stage_end else (("ema", ema, True),)
                eval_max = None if g_step == total_steps else args.dev_eval_max
                for tag, net, is_ema in eval_targets:
                    rep = evaluate_nest_h2h(
                        net, outer_model, dv, outer_an, nest_an,
                        s_cfg_n, r_cfg_n, s_cfg_o, r_cfg_o, s_mask, r_mask, bg_r, pairs_in, device,
                        batch_size=args.batch, max_cycles=eval_max,
                    )
                    sn, dl = rep["nest_10km"], rep["delta_nest_minus_outer"]
                    obj = (
                        sn["mslp_hpa_f12_60"]
                        + 0.14 * sn["temp_f_f12_60"]
                        + 0.12 * sn["dew_f_f12_60"]
                        + 0.25 * sn["wind10_ms_f12_60"]
                        + 0.04 * sn["z850_m_f12_60"]
                    )
                    LOG.info(
                        "DEV 2025 NEST [%s] step %d: MSLP=%.4f(%+.4f) T=%.3f(%+.3f) Td=%.3f(%+.3f) "
                        "W10=%.3f(%+.3f) Z850=%.2f(%+.2f) wet_auc=%.3f obj=%.4f",
                        tag, g_step,
                        sn["mslp_hpa_f12_60"], dl.get("mslp_hpa_f12_60", 0),
                        sn["temp_f_f12_60"], dl.get("temp_f_f12_60", 0),
                        sn["dew_f_f12_60"], dl.get("dew_f_f12_60", 0),
                        sn["wind10_ms_f12_60"], dl.get("wind10_ms_f12_60", 0),
                        sn["z850_m_f12_60"], dl.get("z850_m_f12_60", 0),
                        sn.get("wet3h_auc_f12_60", 0), obj,
                    )
                    fname = "best_ema.pt" if is_ema else "best.pt"
                    jname = "eval_2025_ema.json" if is_ema else "eval_2025.json"
                    if (not is_ema and obj < best_obj) or (is_ema and obj < best_ema_obj):
                        if is_ema:
                            best_ema_obj = obj
                        else:
                            best_obj = obj
                        torch.save({
                            "version": NEST_VERSION,
                            "state": {k: v.cpu() for k, v in net.state_dict().items()},
                            "step": g_step, "params": n_params, "obj": obj,
                            "widths": tuple(args.widths),
                            "outer_ckpt": str(args.outer_ckpt.name),
                            "grid": {"nx": nest_grid.nx, "ny": nest_grid.ny, "dx_m": nest_grid.dx_m, "dy_m": nest_grid.dy_m},
                            "dev_2025": rep,
                        }, out_dir / fname)
                        (out_dir / jname).write_text(json.dumps(rep, indent=2) + "\n")

    # Automatically run untouched 2026 H2H evaluation on best_ema.pt
    best_p = out_dir / "best_ema.pt"
    if best_p.is_file():
        ck_b = torch.load(best_p, map_location=device, weights_only=False)
        nest_model.load_state_dict(ck_b["state"])
        te = _load_split_ram_v3(
            2026, 2027, q_ids, stride_h=12,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            use_atlantic_buoys=use_atl,
        )
        rep26 = evaluate_nest_h2h(
            nest_model, outer_model, te, outer_an, nest_an,
            s_cfg_n, r_cfg_n, s_cfg_o, r_cfg_o, s_mask, r_mask, bg_r, pairs_in, device,
            batch_size=args.batch,
        )
        (out_dir / "eval_2026.json").write_text(json.dumps(rep26, indent=2) + "\n")
        LOG.info("TEST 2026 NEST FINAL (step %s): %s", ck_b["step"], rep26["nest_10km"])
        LOG.info("TEST 2026 OUTER REF:              %s", rep26["outer_21km"])
        LOG.info("TEST 2026 DELTA (nest - outer):   %s", rep26["delta_nest_minus_outer"])


if __name__ == "__main__":
    main()
