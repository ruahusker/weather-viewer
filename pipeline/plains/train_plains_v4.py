"""PlainsNet-v4: PhysicsPlainsNet (v3.5) + frozen 100% obs-only NeuralQGCore hybrid adapter.

Architecture (`V4_VERSION = "plains-v4-nqg-bf-1"`):
  - Wraps `PhysicsPlainsNet` (`v3.5`, bias_free=True, BuoyGraftedPlainsNet + PhysicsPriorAdapter).
  - Adds a strictly zero-initialized `NeuralQGAdapter` (`out_dim=128` surface + `out_dim=128`
    upper-air) consuming station-sampled 3-hourly rollout trajectories from the frozen,
    100% observation-only `NeuralQGCore` (`mslp_anom, z500_anom, z850_anom, t_c, td_c,
    u500_ms, v500_ms, thick_anom`, plus lead-relative deltas and lead encodings), linearly
    interpolated to arbitrary forecast hours `F01..F60`.
  - Exact parity with `PhysicsPlainsNet v3.5` at initialization; zero NWP, reanalysis, or
    USCRN inputs anywhere in training, calibration, selection, or production.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoys import STATIONS as BUOY_STATIONS
from .conditions import blend_core_series
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .neural_qg import (
    NeuralQGAnalyzer,
    NeuralQGCore,
    NeuralQGGrid,
    STATE_CHANNELS,
    sample_sites,
)
from .network import Batch, PlainsNet, batch
from .observations import LEVELS, UPPER
from .physics_priors import (
    PhysicsPlainsNet,
    hydrostatic_hypsometric_loss,
    load_v35_checkpoint,
    surface_consistency_loss,
)
from .records import History, coordinates, target_ids, training_surface, upper_history
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v34 import _blend_multi, _short_lead_sample
from .train_plains_v35 import HYPSO_W, SURF_CONS_W, _lw_from_map
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import GAUGE_QC, build, components, event6, gauge_targets, parse_date, temperature_normals
from .verification import station_pixels

LOG = logging.getLogger(__name__)
V4_VERSION = "plains-v4-nqg-bf-1"
OUT_ROOT = ROOT / "training" / "physics_20261226" / "v4_plains_nqg_bf"
NQG_DIR = ROOT / "training" / "physics_20261226" / "w20_neural_qg"
V34_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
V35_ROOT = ROOT / "training" / "physics_20261226" / "v35_plains_phys_bf"
CORE9_V3_BLEND = {"1-3": 0.0, "4-12": 0.6, "13-24": 0.75, "25-36": 0.75, "37-48": 0.67, "49-60": 0.67}
NQG_SCALE = (10.0, 120.0, 80.0, 12.0, 12.0, 18.0, 18.0, 120.0)
KNOT_LEADS = tuple(range(0, 61, 3))

MEMBER_SPECS_V4 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 41101, "lr": 8.5e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 41202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 41303, "lr": 8.0e-4},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _interp_knots(knots: Tensor, leads: Tensor) -> Tensor:
    """Linearly interpolate 3-hourly NeuralQG knots (B, K, N, C) to arbitrary leads (B, L)."""
    # K = 21 covers 0..60 every 3h
    k_max = knots.size(1) - 1
    pos = (leads.float() / 3.0).clamp(0.0, float(k_max) - 1e-4)
    lo = pos.floor().long()  # (B, L)
    hi = (lo + 1).clamp_max(k_max)
    w = (pos - lo.float()).unsqueeze(-1).unsqueeze(-1)  # (B, L, 1, 1)
    idx_lo = lo[:, :, None, None].expand(-1, -1, knots.size(2), knots.size(3))
    idx_hi = hi[:, :, None, None].expand(-1, -1, knots.size(2), knots.size(3))
    return (1.0 - w) * knots.gather(1, idx_lo) + w * knots.gather(1, idx_hi)


class NeuralQGAdapter(nn.Module):
    """Strictly zero-initialized adapter mapping NeuralQGCore station trajectories to hidden features."""

    def __init__(self, out_dim: int = 128, hidden: int = 96) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor(NQG_SCALE, dtype=torch.float32))
        in_dim = STATE_CHANNELS * 2 + 3  # current state + delta-from-F00 + lead encodings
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
        cur = _interp_knots(nqg_knots, leads)  # (B, L, N, 8)
        f0 = nqg_knots[:, :1]
        cur_n = (cur / self.scale).clamp(-6.0, 6.0)
        dlt_n = ((cur - f0) / self.scale).clamp(-6.0, 6.0)
        lt = leads.float().unsqueeze(-1)
        lfeat = torch.cat(
            (lt / 60.0, torch.log1p(lt.clamp_min(0.0)) / 4.0, torch.exp(-lt / 12.0)), dim=-1
        ).unsqueeze(2).expand(-1, -1, nqg_knots.size(2), -1)
        return self.out(self.net(torch.cat((cur_n, dlt_n, lfeat), dim=-1)))


class PlainsNetV4(nn.Module):
    """PhysicsPlainsNet (v3.5) augmented with frozen NeuralQGCore dynamic guidance."""

    def __init__(
        self,
        base: PlainsNet,
        coords: np.ndarray,
        radios: np.ndarray,
        buoy_dropout: float = 0.15,
        bias_free: bool = True,
    ) -> None:
        super().__init__()
        self.phys_net = PhysicsPlainsNet(base, coords, radios, buoy_dropout=buoy_dropout, bias_free=bias_free)
        self.nqg_surf = NeuralQGAdapter(out_dim=128, hidden=96)
        self.nqg_air = NeuralQGAdapter(out_dim=128, hidden=96)

    def forward(
        self,
        data: Batch,
        buoy_seq: Tensor,
        q: Tensor,
        nqg_surf_knots: Tensor,
        nqg_raob_knots: Tensor,
    ) -> tuple[Tensor, Tensor]:
        b_net = self.phys_net.graft.base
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

        buoy_surf, buoy_air = self.phys_net.graft.adapter(hubs, buoy_seq, data.leads, data.balloon_leads, q)
        extra = buoy_surf if extra is None else extra + buoy_surf
        evolving_air = buoy_air if evolving_air is None else evolving_air + buoy_air

        phys_surf = self.phys_net.physics(data.surface, data.leads, q)
        extra = extra + phys_surf

        # Inject frozen NeuralQGCore 3-hourly rollout features (strictly zero-init at step 0!)
        extra = extra + self.nqg_surf(nqg_surf_knots, data.leads)
        nqg_a = self.nqg_air(nqg_raob_knots, data.balloon_leads)
        evolving_air = nqg_a if evolving_air is None else evolving_air + nqg_a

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
        surface = torch.cat((td, wind, p, sky, vis, spread, prob, amount, raw[..., 12:].sigmoid()), dim=-1)
        ua = b_net.balloon_head(aloft, data.balloon_times, data.balloon_leads, evolving_air)
        weight = torch.exp(-data.balloon_leads.float() / 30)[:, :, None, None, None]
        prediction = ua.unflatten(-1, (len(LEVELS), len(UPPER))) + profile[:, None] * weight
        return surface, b_net.a0 + b_net.ad * prediction


@torch.inference_mode()
def rollout_nqg_knots(
    nqg: NeuralQGCore,
    analyzer: NeuralQGAnalyzer,
    hist: History,
    issues: np.ndarray,
    buoy_obs: np.ndarray,
    buoy_first: int,
    q_all: np.ndarray,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Compute frozen 3-hourly NeuralQGCore knots (B, 21, N_q, 8) and (B, 21, N_raob, 8)."""
    idx0 = issues - hist.start
    s0_h = hist.surface[idx0][:, q_all]
    sm3 = hist.surface[np.maximum(0, idx0 - 3)][:, q_all]
    sm6 = hist.surface[np.maximum(0, idx0 - 6)][:, q_all]
    u0 = np.clip(idx0 // 12, 0, len(hist.upper) - 1)
    um1 = np.maximum(0, u0 - 1)
    i500, i850 = LEVELS.index(500), LEVELS.index(850)

    def _b_slice(offset: int) -> np.ndarray:
        bi = issues - buoy_first - 1 - offset
        ok = (bi >= 0) & (bi < len(buoy_obs))
        arr = np.full((len(issues), len(BUOY_STATIONS), 5), np.nan, dtype=np.float32)
        if ok.any():
            arr[ok] = buoy_obs[bi[ok]]
        return arr

    b0, bm3, bm6 = _b_slice(0), _b_slice(3), _b_slice(6)
    s0_g, ctx_g = analyzer.build_inputs(
        s0_h[:, :, 6] + 1000.0, sm3[:, :, 6] + 1000.0, sm6[:, :, 6] + 1000.0,
        s0_h[:, :, 0], sm3[:, :, 0], s0_h[:, :, 1],
        hist.upper[u0, :, i500, 4], hist.upper[um1, :, i500, 4],
        hist.upper[u0, :, i850, 4], hist.upper[um1, :, i850, 4],
        hist.upper[u0, :, i500, 2], hist.upper[u0, :, i500, 3],
        buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
        buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
    )
    out = nqg(
        torch.from_numpy(s0_g).to(device),
        torch.from_numpy(ctx_g).to(device),
        torch.from_numpy(issues).to(device),
        KNOT_LEADS,
    )  # (B, 21, 8, NY, NX)
    surf_k = sample_sites(out, s_cfg).permute(0, 1, 3, 2).contiguous()  # (B, 21, N_q, 8)
    raob_k = sample_sites(out, r_cfg).permute(0, 1, 3, 2).contiguous()  # (B, 21, N_r, 8)
    return surf_k, raob_k


def save_v4_checkpoint(model: PlainsNetV4, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V4_VERSION,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v4_checkpoint(
    path: Path, normals: np.ndarray, coords: np.ndarray, radios: np.ndarray, device: str | torch.device = "cpu"
) -> tuple[PlainsNetV4, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V4_VERSION:
        raise ValueError(f"Unexpected v4 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = PlainsNetV4(base, coords, radios, buoy_dropout=0.0, bias_free=True)
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta


def _load_frozen_nqg(nqg_dir: Path, device: torch.device) -> tuple[NeuralQGCore, NeuralQGAnalyzer, dict, dict]:
    ck = torch.load(nqg_dir / "best.pt", map_location="cpu", weights_only=True)
    sites = catalog()
    q_ids = target_ids(sites["surface"])
    s_coords = coordinates(sites["surface"])[q_ids][:, :2]
    r_coords = coordinates(sites["balloons"])[:, :2]
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)
    an = NeuralQGAnalyzer(s_coords, r_coords, buoy_lonlat=b_coords, grid=NeuralQGGrid())
    nqg = NeuralQGCore(grid=an.grid, hidden=int(ck.get("hidden", 48))).to(device)
    nqg.load_state_dict(ck["state"], strict=True)
    nqg.eval().requires_grad_(False)
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.surf_sample.items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.raob_sample.items()}
    return nqg, an, s_cfg, r_cfg


def _eval_v4(
    model: PlainsNetV4,
    nqg: NeuralQGCore,
    an: NeuralQGAnalyzer,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    dv_hours: np.ndarray,
    q_all: np.ndarray,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    device: torch.device,
) -> float:
    qt_all = torch.from_numpy(q_all).to(device)
    model.eval()
    vals = []
    with torch.inference_mode():
        for i in range(0, min(len(dv_hours), 160), 16):
            hv = dv_hours[i : i + 16]
            wv = hist.inputs(hv)
            bv = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hv)).to(device)
            batv = _to_device(batch(wv, EVAL_LEADS), device)
            skv, rkv = rollout_nqg_knots(nqg, an, hist, hv, buoy_obs, buoy_first, q_all, s_cfg, r_cfg, device)
            tv, pv = hist.labels(hv, EVAL_LEADS, q_all)
            l2d = np.broadcast_to(EVAL_LEADS[None, :], (len(hv), len(EVAL_LEADS)))
            wv6 = event6(hist, hv, l2d, q_all)
            fv, av = model(batv, bv, qt_all, skv, rkv)
            lv = components(
                fv, torch.from_numpy(tv).to(device), av, torch.from_numpy(pv).to(device),
                torch.from_numpy(wv6).to(device), batv.leads,
            ).sum()
            vals.append(float(lv.item()))
    return float(np.mean(vals))


def _train_member(
    spec: dict,
    nqg_dir: Path,
    steps: int = 4000,
    batch_size: int = 12,
    queries: int = 80,
    init_v35: bool = True,
    freeze_phys: bool = False,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    member = int(spec["member"])
    ckpt = OUT_ROOT / f"member-{member}.pt"
    if ckpt.is_file():
        LOG.info("Skipping existing v4 member-%d (%s)", member, ckpt)
        return ckpt
    device = training_device()
    rng = np.random.default_rng(int(spec["seed"]))
    torch.manual_seed(int(spec["seed"]))

    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    tr_start, tr_end = parse_date("2014-01-01"), parse_date("2025-01-01")
    dv_start, dv_end = parse_date("2025-01-01"), parse_date("2026-01-01")

    norm_path = OUT_ROOT / "normals.npy"
    if norm_path.is_file():
        normals = np.load(norm_path, allow_pickle=False)
    else:
        src_norm = V35_ROOT / "normals.npy"
        normals = np.load(src_norm, allow_pickle=False) if src_norm.is_file() else temperature_normals(tr_start, tr_end)
        np.save(norm_path, normals, allow_pickle=False)

    LOG.info("Loading 2014-2026 History for PlainsNet-v4 member-%d (device=%s init_v35=%s)", member, device, init_v35)
    # Match v3.5 exactly (no surface-2013.npy required!)
    span_end = dv_end + HORIZON + 24
    hist_all = History(tr_start, training_surface(tr_start, span_end), upper_history(tr_start, span_end))
    buoy_obs, buoy_first = _load_buoy_range(2014, 2025)
    nqg, an, s_cfg, r_cfg = _load_frozen_nqg(nqg_dir, device)

    base = build(
        normals, depth=int(spec["depth"]), dropout=float(spec["dropout"]),
        upstream=True, adaptive=True, evolve=True,
    )
    model = PlainsNetV4(base, coords, radios, buoy_dropout=0.15, bias_free=True).to(device)
    if init_v35:
        v35_ckpt = V35_ROOT / f"member-{member}.pt"
        if not v35_ckpt.is_file():
            raise FileNotFoundError(f"Missing v3.5 warm-start checkpoint: {v35_ckpt}")
        obj35 = torch.load(v35_ckpt, map_location="cpu", weights_only=True)
        model.phys_net.load_state_dict(obj35["state"], strict=True)
        LOG.info("Warm-started phys_net from %s (v3.5 meta val_ema=%s)", v35_ckpt.name, obj35.get("meta", {}).get("val_ema"))

    ema = PlainsNetV4(
        build(normals, depth=int(spec["depth"]), dropout=0.0, upstream=True, adaptive=True, evolve=True),
        coords, radios, buoy_dropout=0.0, bias_free=True,
    ).to(device)
    ema.load_state_dict(model.state_dict())

    if init_v35:
        if freeze_phys:
            model.phys_net.eval().requires_grad_(False)
            param_groups = [
                {"params": list(model.nqg_surf.parameters()) + list(model.nqg_air.parameters()), "lr": 1.0e-3},
            ]
            opt = torch.optim.AdamW(param_groups, weight_decay=5.0e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5.0e-5)
        else:
            param_groups = [
                {"params": list(model.phys_net.parameters()), "lr": 1.5e-4},
                {"params": list(model.nqg_surf.parameters()) + list(model.nqg_air.parameters()), "lr": 8.0e-4},
            ]
            opt = torch.optim.AdamW(param_groups, weight_decay=2.0e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-5)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=float(spec["lr"]), weight_decay=2.0e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=float(spec["lr"]) * 0.05)

    tr_hours = np.arange(tr_start + 72, tr_end - HORIZON - 1, dtype=np.int64)
    dv_hours = np.arange(dv_start + 24, dv_end - HORIZON - 1, 24, dtype=np.int64)
    q_pos = {int(s): i for i, s in enumerate(q_all.tolist())}

    # Step 0 exact parity baseline vs v3.5!
    best_val = _eval_v4(ema, nqg, an, hist_all, buoy_obs, buoy_first, dv_hours, q_all, s_cfg, r_cfg, device)
    LOG.info("v4 m%d STEP-0 BASELINE val_ema=%.5f (must match v3.5 parity)", member, best_val)
    save_v4_checkpoint(ema, ckpt, {**spec, "step": 0, "val_ema": round(best_val, 5), "nqg_sha": _sha(nqg_dir / "best.pt"), "init_v35": init_v35})

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        if freeze_phys:
            model.phys_net.eval()
            model.nqg_surf.train()
            model.nqg_air.train()
        else:
            model.train()
        h = rng.choice(tr_hours, size=batch_size, replace=False)
        leads_2d = _short_lead_sample(rng, batch_size, 6)
        q_sub = rng.choice(q_all, size=queries, replace=False)
        q_idx = torch.tensor([q_pos[int(s)] for s in q_sub], dtype=torch.long, device=device)
        qt = torch.from_numpy(q_sub).to(device)

        win = hist_all.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, leads_2d), device)
        sk_all, rk_all = rollout_nqg_knots(nqg, an, hist_all, h, buoy_obs, buoy_first, q_all, s_cfg, r_cfg, device)
        sk_sub = sk_all.index_select(2, q_idx)

        truth_np, prof_np = hist_all.labels(h, leads_2d, q_sub)
        w6_np = event6(hist_all, h, leads_2d, q_sub)
        opt.zero_grad(set_to_none=True)
        f, a = model(bat, bseq, qt, sk_sub, rk_all)
        loss = components(
            f, torch.from_numpy(truth_np).to(device), a, torch.from_numpy(prof_np).to(device),
            torch.from_numpy(w6_np).to(device), bat.leads,
        ).sum()
        loss = loss + HYPSO_W * hydrostatic_hypsometric_loss(a) + SURF_CONS_W * surface_consistency_loss(f)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(0.996).add_(mp, alpha=0.004)

        if step in (1, 100) or step % 500 == 0 or step == steps:
            LOG.info("v4 m%d step %d/%d loss=%.4f elapsed=%.1fs", member, step, steps, loss.item(), time.monotonic() - t0)
        if step % 500 == 0 or step == steps:
            vmean = _eval_v4(ema, nqg, an, hist_all, buoy_obs, buoy_first, dv_hours, q_all, s_cfg, r_cfg, device)
            LOG.info("v4 m%d VAL step=%d val_ema=%.5f (best=%.5f)", member, step, vmean, best_val)
            if vmean < best_val:
                best_val = vmean
                save_v4_checkpoint(ema, ckpt, {**spec, "step": step, "val_ema": round(vmean, 5), "nqg_sha": _sha(nqg_dir / "best.pt"), "init_v35": init_v35})
        if step % 500 == 0:
            thermal_backoff(time.monotonic() - t0)
    return ckpt


@torch.inference_mode()
def cmd_verify(nqg_dir: Path) -> None:
    """Strict untouched 2026 verification (288 starts, ASOS + 128 rural USCRN + radiosondes) vs live fart-core9-v3."""
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    from .train_plains_v32 import load_v32_checkpoint

    n34 = np.load(V34_ROOT / "normals.npy", allow_pickle=False)
    m34 = [load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    n35 = np.load(V35_ROOT / "normals.npy", allow_pickle=False)
    m35 = [load_v35_checkpoint(V35_ROOT / f"member-{k}.pt", n35, coords, radios, device)[0] for k in (1, 2, 3)]
    n4 = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    m4 = [load_v4_checkpoint(OUT_ROOT / f"member-{k}.pt", n4, coords, radios, device)[0] for k in (1, 2, 3)]
    nqg, an, s_cfg, r_cfg = _load_frozen_nqg(nqg_dir, device)

    lw_c9 = _lw_from_map(CORE9_V3_BLEND)
    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)
    terrain_coef = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)

    names = ("core9_v3_live", "core9_v4_34_4", "core9_v4_35_4", "core12_34_35_4")
    vars_m = ("temp_f", "dew_f", "wind_mph", "pressure_hpa", "uscrn_temp_f")
    idx_ch = {"temp_f": 0, "dew_f": 1, "wind_mph": 4, "pressure_hpa": 6}
    err = {nm: {v: np.zeros(len(issues), dtype=np.float64) for v in vars_m} for nm in names}
    cnt = {nm: {v: np.zeros(len(issues), dtype=np.float64) for v in vars_m} for nm in names}
    ua_t_err = {nm: 0.0 for nm in names}
    ua_t_cnt = {nm: 0 for nm in names}
    qt = torch.from_numpy(q_all).to(device)

    for i in range(0, len(issues), 12):
        h = issues[i : min(i + 12, len(issues))]
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, EVAL_LEADS), device)
        sk, rk = rollout_nqg_knots(nqg, an, hist, h, buoy_obs, buoy_first, q_all, s_cfg, r_cfg, device)
        p_v2a, a_v2a = v2a.predict(win, EVAL_LEADS)
        o34 = [m(bat, bseq, qt) for m in m34]
        o35 = [m(bat, bseq, qt) for m in m35]
        o4 = [m(bat, bseq, qt, sk, rk) for m in m4]
        p34, a34 = _combine_ensemble([o[0].cpu().numpy() for o in o34]), np.mean([o[1].cpu().numpy() for o in o34], axis=0)
        p35, a35 = _combine_ensemble([o[0].cpu().numpy() for o in o35]), np.mean([o[1].cpu().numpy() for o in o35], axis=0)
        p4, a4 = _combine_ensemble([o[0].cpu().numpy() for o in o4]), np.mean([o[1].cpu().numpy() for o in o4], axis=0)

        preds = {
            "core9_v3_live": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35)]), lw_c9), 0.573333 * (0.5 * (a34 + a35)) + (1 - 0.573333) * a_v2a),
            "core9_v4_34_4": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p4)]), lw_c9), 0.573333 * (0.5 * (a34 + a4)) + (1 - 0.573333) * a_v2a),
            "core9_v4_35_4": (blend_core_series(p_v2a, _blend_multi([(1.0, p35), (1.0, p4)]), lw_c9), 0.573333 * (0.5 * (a35 + a4)) + (1 - 0.573333) * a_v2a),
            "core12_34_35_4": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p4)]), lw_c9), 0.573333 * ((a34 + a35 + a4) / 3.0) + (1 - 0.573333) * a_v2a),
        }
        y_surf, y_prof = hist.labels(h, EVAL_LEADS, q_all)
        y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start][..., 0]
        valid = (h[:, None] + EVAL_LEADS).ravel()

        for nm, (ps, pa) in preds.items():
            for vn, ci in idx_ch.items():
                yg = y_surf[..., ci]
                ok = np.isfinite(yg) & np.isfinite(ps[..., ci])
                err[nm][vn][i : i + len(h)] += np.where(ok, np.abs(ps[..., ci] - yg), 0.0).sum(axis=(1, 2))
                cnt[nm][vn][i : i + len(h)] += ok.sum(axis=(1, 2))
            px = constrain(uscrn_grid.surface(ps.reshape(-1, len(v2a.ids), ps.shape[-1]), valid, terrain_coef))
            up = px.reshape(len(h), len(EVAL_LEADS), len(uscrn_sites), -1)[..., 0]
            ok_u = np.isfinite(y_u) & np.isfinite(up)
            err[nm]["uscrn_temp_f"][i : i + len(h)] += np.where(ok_u, np.abs(up - y_u), 0.0).sum(axis=(1, 2))
            cnt[nm]["uscrn_temp_f"][i : i + len(h)] += ok_u.sum(axis=(1, 2))
            ok_a = np.isfinite(y_prof[..., 0]) & np.isfinite(pa[..., 0])
            ua_t_err[nm] += float(np.where(ok_a, np.abs(pa[..., 0] - y_prof[..., 0]), 0.0).sum())
            ua_t_cnt[nm] += int(ok_a.sum())

    weeks = issues // 168
    summary: dict = {"verified_utc": datetime.now(UTC).isoformat(), "starts": int(len(issues)), "uscrn_sites": int(len(uscrn_sites)), "models": {}}
    base_nm = "core9_v3_live"
    for nm in names:
        row = {"ua_T": round(ua_t_err[nm] / max(1, ua_t_cnt[nm]), 4)}
        for vn in vars_m:
            m_val = float(err[nm][vn].sum() / max(1, cnt[nm][vn].sum()))
            entry = {"mae": round(m_val, 5)}
            if nm != base_nm:
                lo, hi = _bootstrap_mae_diff(err[nm][vn] - err[base_nm][vn], cnt[nm][vn], weeks)
                b_val = float(err[base_nm][vn].sum() / max(1, cnt[base_nm][vn].sum()))
                entry["diff_vs_core9v3"] = round(m_val - b_val, 5)
                entry["ci95"] = [round(lo, 5), round(hi, 5)]
            row[vn] = entry
        summary["models"][nm] = row
    best_cand = min(("core9_v4_34_4", "core9_v4_35_4", "core12_34_35_4"), key=lambda k: summary["models"][k]["temp_f"]["mae"])
    bc = summary["models"][best_cand]
    bl = summary["models"][base_nm]
    summary["best_candidate"] = best_cand
    summary["beats_core9_v3_all5"] = all(bc[v]["mae"] < bl[v]["mae"] for v in vars_m)
    out_path = OUT_ROOT / "verification_2026.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    LOG.info("PLAINS-V4 VERIFY 2026 best=%s beats_core9_v3_all5=%s summary=%s",
             best_cand, summary["beats_core9_v3_all5"], json.dumps(summary["models"]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--nqg-dir", type=Path, default=NQG_DIR)
    ap.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--no-init-v35", action="store_true")
    ap.add_argument("--freeze-phys", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    for spec in MEMBER_SPECS_V4:
        if spec["member"] in args.members:
            _train_member(spec, args.nqg_dir, steps=args.steps, batch_size=args.batch_size,
                          init_v35=not args.no_init_v35, freeze_phys=args.freeze_phys)
    if args.verify:
        cmd_verify(args.nqg_dir)
    LOG.info("DONE_PLAINS_V4")


if __name__ == "__main__":
    main()
