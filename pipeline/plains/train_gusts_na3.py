"""Train, distill, calibrate & verify `GustResNet-v3` (`NeuralAtmos-v3`-fed) on M1 Pro.

Extends `GustResNet-v2` (`87 + 8 = 95` features) with the `14` `NeuralAtmos-v3`
3D atmospheric physics channels (`109` total features), loaded from compact
`gust_na3_phys.npz` (~50 MB) so M1 Pro trains comfortably under `<3 GB` RAM.

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Train  : `2020-2024` `strict18/hydro` + `minute_wind` + `train_phys`
  - Dev    : `2025` `blend/hydro` + `minute_wind` + `dev_phys` (tail calibration)
  - Verify : untouched `2026` `blend/test_hydro` + `minute_wind` + `test_phys`
             directly head-to-head against LIVE `fart-gust-fast-v1`!

Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import seasonal
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .calibrate_gusts_v21 import LEAD_BANDS
from .distill_specialists_fast import (
    FastMLPNet,
    FastMLPNumPy,
    _gust_prior_np,
    _softmax_np,
    save_fast_npz,
)
from .gusts import BINS, CUTOFFS, IDENTITY, fields, redistribute
from .observations import KT_MPH
from .precip_cases import WIDTH
from .train_gusts import BANDS, Observed, compare, examples, reference, tune_tails
from .train_gusts_v2 import EXTRA_FEATURES, _ResBlock, _data_paths, _update_ema, augment_features

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "gusts_na3_v3_20261230"
PHYS_NPZ = ROOT / "training" / "na3_phys_hydro_20261230" / "gust_na3_phys.npz"
LIVE_GUST_DIR = ROOT / "releases" / "fart-gust-fast-v1"
NA3_PHYS_DIM = 14
IN_DIM_V3 = WIDTH + EXTRA_FEATURES + NA3_PHYS_DIM  # 109
VERSION_V3 = "gust-na3-v3"
SEEDS = (5101, 5202, 5303)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def augment_with_phys(raw_x: np.ndarray, phys: np.ndarray) -> np.ndarray:
    """Append 8 deterministic wind features + 14 `NeuralAtmos-v3` 3D physics channels."""
    aug = augment_features(raw_x)
    p = np.nan_to_num(phys.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate((aug, p), axis=1).astype(np.float32, copy=False)


class GustNA3ResNet(nn.Module):
    """Pre-LayerNorm residual gust network conditioned on `NeuralAtmos-v3` 3D physics."""

    def __init__(self, in_dim: int = IN_DIM_V3, dim: int = 128, blocks: int = 3, dropout: float = 0.10) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self.blocks = int(blocks)
        self.register_buffer("center", torch.zeros(self.in_dim))
        self.register_buffer("scale", torch.ones(self.in_dim))
        self.register_buffer("bins", torch.arange(BINS, dtype=torch.float32), persistent=False)
        self.proj = nn.Linear(self.in_dim, self.dim)
        self.res = nn.ModuleList(_ResBlock(self.dim, dropout) for _ in range(self.blocks))
        self.head = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, BINS))

    def _prior(self, raw_x: Tensor) -> Tensor:
        center = (1.02 * raw_x[:, 4] + 0.41 * raw_x[:, 5] + 1.8) / KT_MPH
        width = 1.5 + 0.061 * center + 0.75 * torch.sqrt(raw_x[:, 25].clamp_min(1.0))
        r = (self.bins - center[:, None]) / width[:, None]
        return -2.5 * torch.log1p(0.25 * r.square())

    def forward(self, raw_x: Tensor, aug_x: Tensor) -> Tensor:
        h = self.proj(((aug_x - self.center) / self.scale).clamp(-6.0, 6.0))
        for blk in self.res:
            h = blk(h)
        return self.head(h) + self._prior(raw_x)


@torch.inference_mode()
def _predict_pdf(model: GustNA3ResNet, raw_x: np.ndarray, phys: np.ndarray, device: torch.device, batch: int = 8192) -> np.ndarray:
    model.eval()
    pdf = np.empty((len(raw_x), BINS), dtype=np.float32)
    for i in range(0, len(raw_x), batch):
        sl = slice(i, min(i + batch, len(raw_x)))
        rx = raw_x[sl].astype(np.float32, copy=False)
        ax = augment_with_phys(rx, phys[sl])
        logits = model(torch.from_numpy(rx).to(device), torch.from_numpy(ax).to(device))
        pdf[sl] = logits.softmax(dim=1).cpu().numpy()
    return pdf


@torch.inference_mode()
def _dev_objective(model: GustNA3ResNet, raw_x: np.ndarray, phys: np.ndarray, peak: np.ndarray, device: torch.device) -> tuple[float, float, float]:
    pdf = _predict_pdf(model, raw_x, phys, device)
    cdf = pdf.cumsum(axis=1)
    truth = np.rint(peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    err = cdf - (np.arange(BINS)[None, :] >= truth[:, None]).astype(np.float32)
    crps = float(np.square(err).sum(axis=1).mean(dtype=np.float64))
    tails = float(np.square(err[:, [c - 1 for c in CUTOFFS]]).sum(axis=1).mean(dtype=np.float64))
    return crps + 5.0 * tails, crps, tails


def _load_phys_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("train_phys", "dev_phys", "test_phys")}


def _predict_live_gust_fast(raw_x: np.ndarray, live_dir: Path) -> np.ndarray:
    cal = json.loads((live_dir / "calibration_fast_v1.json").read_text())
    st = FastMLPNumPy.load(live_dir / "gust_student.npz")
    leads = np.rint(raw_x[:, 25]).astype(np.int64)
    out_pdf = np.empty((len(raw_x), BINS), dtype=np.float32)
    for name, lo, hi in LEAD_BANDS:
        m = (leads >= lo) & (leads <= hi)
        if not m.any():
            continue
        rx = np.ascontiguousarray(raw_x[m], dtype=np.float32)
        pdf = _softmax_np(st.forward_raw(augment_features(rx)) + _gust_prior_np(rx))
        co = np.asarray(cal["tails_by_band"][name], dtype=np.float32)
        if not np.array_equal(co, IDENTITY):
            pdf = redistribute(pdf, co)
        out_pdf[m] = pdf
    return out_pdf


def _crps_tails_np(pdf: np.ndarray, peak: np.ndarray) -> tuple[float, float, float, float]:
    cdf = pdf.cumsum(axis=1)
    truth = np.rint(peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    y_cdf = (np.arange(BINS)[None, :] >= truth[:, None]).astype(np.float64)
    err = cdf.astype(np.float64) - y_cdf
    crps = float(np.square(err).sum(axis=1).mean())
    b40 = float(np.square(err[:, CUTOFFS[0] - 1]).mean())
    b50 = float(np.square(err[:, CUTOFFS[1] - 1]).mean())
    mean_mph = (pdf @ (np.arange(BINS, dtype=np.float32) * KT_MPH)).astype(np.float64)
    mae = float(np.abs(mean_mph - peak.astype(np.float64)).mean())
    return crps, mae, b40, b50


def _save_member(model: GustNA3ResNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": VERSION_V3,
            "in_dim": model.in_dim,
            "dim": model.dim,
            "blocks": model.blocks,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def _load_member(path: Path, device: torch.device) -> GustNA3ResNet:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != VERSION_V3:
        raise ValueError(f"Unexpected GustNA3ResNet version: {obj.get('version')}")
    m = GustNA3ResNet(in_dim=obj["in_dim"], dim=obj["dim"], blocks=obj["blocks"])
    m.load_state_dict(obj["state"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def cmd_all(
    out_dir: Path,
    phys_npz: Path,
    steps: int,
    kd_steps: int,
    batch_size: int,
    *,
    skip_teachers: bool = False,
    skip_kd: bool = False,
    h1: int = 160,
    h2: int = 96,
    kd_wd: float = 2.0e-3,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, test_path = _data_paths()
    phys_d = _load_phys_npz(phys_npz)

    tr_data, tr_y = examples(train_path)
    dv_data, _ = examples(dev_path, selection=True)
    te_data, _ = examples(test_path, selection=False)

    tr_p, dv_p, te_p = phys_d["train_phys"], phys_d["dev_phys"], phys_d["test_phys"]
    if len(tr_p) != len(tr_data.x) or len(dv_p) != len(dv_data.x) or len(te_p) != len(te_data.x):
        raise ValueError(
            f"Phys alignment mismatch: tr={len(tr_p)}/{len(tr_data.x)} dv={len(dv_p)}/{len(dv_data.x)} te={len(te_p)}/{len(te_data.x)}"
        )

    device = training_device()
    y_all = np.rint(tr_data.peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    ordinal = torch.arange(BINS, device=device)
    tail_idx = [c - 1 for c in CUTOFFS]
    check_every = max(1500, steps // 12)

    # 1. Train 3-seed GustNA3ResNet ensemble (or reload saved checkpoints)
    members: list[GustNA3ResNet] = []
    if skip_teachers:
        for mi in range(1, len(SEEDS) + 1):
            ckpt = out_dir / f"gust-na3-{mi}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing saved teacher checkpoint: {ckpt}")
            members.append(_load_member(ckpt, device))
        LOG.info("Loaded %d saved Gust-NA3 teacher checkpoints from %s", len(members), out_dir)
    else:
        for mi, seed in enumerate(SEEDS, start=1):
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            model = GustNA3ResNet(in_dim=IN_DIM_V3, dim=128, blocks=3, dropout=0.10)
            s_idx = rng.choice(len(tr_data.x), size=min(50000, len(tr_data.x)))
            s_aug = torch.from_numpy(augment_with_phys(tr_data.x[s_idx], tr_p[s_idx]))
            model.center.copy_(s_aug.mean(0))
            model.scale.copy_(s_aug.std(0).clamp_min(0.01))
            model.to(device)
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.02)

            ckpt = out_dir / f"gust-na3-{mi}.pt"
            best_obj, best_step = float("inf"), 0
            t0 = last_t = time.monotonic()
            for step in range(1, steps + 1):
                now_t = time.monotonic()
                thermal_backoff(now_t - last_t)
                last_t = now_t
                idx = rng.integers(len(tr_data.x), size=batch_size)
                rx = tr_data.x[idx].astype(np.float32)
                ax = augment_with_phys(rx, tr_p[idx])
                raw_t = torch.from_numpy(rx).to(device)
                aug_t = torch.from_numpy(ax).to(device)
                truth = torch.from_numpy(y_all[idx]).to(device)

                warm = min(1.0, step / 300.0)
                cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
                opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

                model.train()
                opt.zero_grad(set_to_none=True)
                logits = model(raw_t, aug_t)
                cdf = logits.softmax(dim=1).cumsum(dim=1)
                err = cdf - (ordinal >= truth[:, None]).float()
                loss = F.cross_entropy(logits, truth) + 0.35 * err.square().sum(dim=1).mean() + 1.5 * err[:, tail_idx].square().sum(dim=1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
                opt.step()
                _update_ema(ema, model, 0.998 if step > 400 else 0.96)

                if step == 1 or step % check_every == 0 or step == steps:
                    obj_e, crps_e, tail_e = _dev_objective(ema, dv_data.x, dv_p, dv_data.peak, device)
                    if obj_e < best_obj:
                        best_obj, best_step = obj_e, step
                        _save_member(ema, ckpt, {"member": mi, "seed": seed, "step": best_step, "best_dev_obj": best_obj})
                    LOG.info(
                        "Gust-NA3 m%d %d/%d loss=%.4f dev=%.5f best=%.5f@%d crps=%.5f tail=%.5f (%.1fs)",
                        mi, step, steps, float(loss.detach()), obj_e, best_obj, best_step, crps_e, tail_e, time.monotonic() - t0,
                    )
            members.append(_load_member(ckpt, device))

    # 2. Distill ensemble -> pure-NumPy FastMLPNet (109 -> 96 -> 64 -> BINS)
    student_path = out_dir / "gust_na3_student.npz"
    best_kd = float("inf")
    if skip_kd:
        if not student_path.is_file():
            raise FileNotFoundError(f"Missing saved student checkpoint: {student_path}")
        LOG.info("Reusing saved student %s", student_path)
    else:
        rng = np.random.default_rng(20261230)
        torch.manual_seed(20261230)
        student = FastMLPNet(in_dim=IN_DIM_V3, out_dim=BINS, h1=h1, h2=h2)
        student.center.copy_(members[0].center.detach().cpu())
        student.scale.copy_(members[0].scale.detach().cpu())
        student.to(device)
        ema_s = copy.deepcopy(student).eval().requires_grad_(False)
        opt_s = torch.optim.AdamW(student.parameters(), lr=2.2e-3, weight_decay=kd_wd)
        t1 = last_s = time.monotonic()
        for step in range(1, kd_steps + 1):
            now_s = time.monotonic()
            thermal_backoff(now_s - last_s)
            last_s = now_s
            idx = rng.integers(len(tr_data.x), size=batch_size)
            rx = tr_data.x[idx].astype(np.float32)
            ax = augment_with_phys(rx, tr_p[idx])
            raw_t = torch.from_numpy(rx).to(device)
            aug_t = torch.from_numpy(ax).to(device)
            truth = torch.from_numpy(y_all[idx]).to(device)
            with torch.no_grad():
                t_logits = sum(m(raw_t, aug_t) for m in members) / len(members)
                t_prob = t_logits.softmax(dim=1).clone()
                prior = members[0]._prior(raw_t).clone()

            warm = min(1.0, step / 300.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / kd_steps))
            opt_s.param_groups[0]["lr"] = float(2.2e-3 * warm * cos)

            student.train()
            opt_s.zero_grad(set_to_none=True)
            lg = student(aug_t) + prior
            loss = F.kl_div(F.log_softmax(lg, dim=1), t_prob, reduction="batchmean") + 0.25 * F.cross_entropy(lg, truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5, error_if_nonfinite=True)
            opt_s.step()
            _update_ema(ema_s, student, 0.998 if step > 400 else 0.96)

            if step == 1 or step % max(1500, kd_steps // 10) == 0 or step == kd_steps:
                ema_s.eval()
                d_pdf = np.empty((len(dv_data.x), BINS), dtype=np.float32)
                with torch.no_grad():
                    for j0 in range(0, len(dv_data.x), 32768):
                        j1 = min(j0 + 32768, len(dv_data.x))
                        d_rx = dv_data.x[j0:j1].astype(np.float32, copy=False)
                        d_ax = augment_with_phys(d_rx, dv_p[j0:j1])
                        d_lg = ema_s(torch.from_numpy(d_ax).to(device)) + members[0]._prior(torch.from_numpy(d_rx).to(device))
                        d_pdf[j0:j1] = d_lg.softmax(dim=1).cpu().numpy()
                d_crps, _, d_b40, d_b50 = _crps_tails_np(d_pdf, dv_data.peak)
                d_obj = d_crps + 5.0 * (d_b40 + d_b50)
                if d_obj < best_kd:
                    best_kd = d_obj
                    save_fast_npz(ema_s, student_path)
                LOG.info("Gust-NA3-KD %d/%d loss=%.4f dev=%.5f best=%.5f (%.1fs)", step, kd_steps, float(loss.detach()), d_obj, best_kd, time.monotonic() - t1)

    # 3. Per-lead-band tail calibration strictly on 2025 dev
    st_np = FastMLPNumPy.load(student_path)
    dv_leads = np.rint(dv_data.x[:, 25]).astype(np.int64)
    dv_raw_ax = augment_with_phys(dv_data.x, dv_p)
    dv_raw_pdf = _softmax_np(st_np.forward_raw(dv_raw_ax) + _gust_prior_np(dv_data.x.astype(np.float32)))
    tails_by_band: dict[str, list[float]] = {}
    for name, lo, hi in LEAD_BANDS:
        m = (dv_leads >= lo) & (dv_leads <= hi)
        if m.sum() < 500:
            tails_by_band[name] = IDENTITY.tolist()
            continue
        sub = Observed(dv_data.x[m], dv_data.peak[m], dv_data.valid[m], dv_data.lead[m], dv_data.station[m], dv_data.source)
        co, _ = tune_tails(sub, fields(dv_raw_pdf[m]))
        tails_by_band[name] = co.tolist()
    cal = {"version": VERSION_V3, "tails_by_band": tails_by_band, "best_kd_dev_obj": round(best_kd, 6) if math.isfinite(best_kd) else None}
    (out_dir / "calibration_na3_v3.json").write_text(json.dumps(cal, indent=2) + "\n")

    # 4. Untouched 2026 H2H Verify vs LIVE fart-gust-fast-v1
    te_leads = np.rint(te_data.x[:, 25]).astype(np.int64)
    te_raw_ax = augment_with_phys(te_data.x, te_p)
    te_st_pdf = _softmax_np(st_np.forward_raw(te_raw_ax) + _gust_prior_np(te_data.x.astype(np.float32)))
    for name, lo, hi in LEAD_BANDS:
        m = (te_leads >= lo) & (te_leads <= hi)
        if m.any():
            co = np.asarray(tails_by_band[name], dtype=np.float32)
            if not np.array_equal(co, IDENTITY):
                te_st_pdf[m] = redistribute(te_st_pdf[m], co)
    te_live_pdf = _predict_live_gust_fast(te_data.x, LIVE_GUST_DIR)

    # Compute exact ensemble PDF too for KD fidelity check
    te_ens_pdf = sum(_predict_pdf(m, te_data.x, te_p, device) for m in members) / len(members)

    st_crps, st_mae, st_b40, st_b50 = _crps_tails_np(te_st_pdf, te_data.peak)
    lv_crps, lv_mae, lv_b40, lv_b50 = _crps_tails_np(te_live_pdf, te_data.peak)
    en_crps, en_mae, en_b40, en_b50 = _crps_tails_np(te_ens_pdf, te_data.peak)

    hist = reference(tr_y, tr_data.source["start"])
    base = hist[seasonal.slot(te_data.valid), te_data.station]
    by_band = {}
    for lo, hi in BANDS:
        use = (te_data.lead >= lo) & (te_data.lead <= hi)
        if not use.any():
            continue
        by_band[f"{lo}-{hi}"] = {
            "n": int(use.sum()),
            "live": compare(te_data, fields(te_live_pdf), base, use),
            "student": compare(te_data, fields(te_st_pdf), base, use),
        }

    gates = {
        "crps_improved": bool(st_crps < lv_crps),
        "mae_improved": bool(st_mae <= lv_mae),
        "b40_no_regress": bool(st_b40 <= lv_b40 + 1.0e-5),
        "b50_no_regress": bool(st_b50 <= lv_b50 + 1.0e-5),
    }
    report = {
        "version": VERSION_V3,
        "approved": all(gates.values()),
        "verified_utc": datetime.now(UTC).isoformat(),
        "overall": {
            "n": int(len(te_data.x)),
            "live": {"crps": round(lv_crps, 5), "mae": round(lv_mae, 5), "b40": round(lv_b40, 6), "b50": round(lv_b50, 6)},
            "teacher": {"crps": round(en_crps, 5), "mae": round(en_mae, 5), "b40": round(en_b40, 6), "b50": round(en_b50, 6)},
            "student": {"crps": round(st_crps, 5), "mae": round(st_mae, 5), "b40": round(st_b40, 6), "b50": round(st_b50, 6)},
        },
        "by_band": by_band,
        "gates": gates,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2) + "\n")
    LOG.info("GUST-NA3-V3 TEST 2026 APPROVED=%s gates=%s", report["approved"], gates)
    LOG.info("OVERALL: CRPS %.5f->%.5f | MAE %.5f->%.5f | B40 %.6f->%.6f | B50 %.6f->%.6f",
             lv_crps, st_crps, lv_mae, st_mae, lv_b40, st_b40, lv_b50, st_b50)


def cmd_smoke() -> None:
    import tempfile

    rx = np.random.randn(8, WIDTH).astype(np.float32)
    rx[:, 4] = 12.0
    rx[:, 5] = 20.0
    rx[:, 25] = 6.0
    ph = np.random.randn(8, NA3_PHYS_DIM).astype(np.float32)
    ax = augment_with_phys(rx, ph)
    assert ax.shape == (8, IN_DIM_V3)
    m = GustNA3ResNet(in_dim=IN_DIM_V3, dim=32, blocks=2)
    lg = m(torch.from_numpy(rx), torch.from_numpy(ax))
    assert lg.shape == (8, BINS) and torch.isfinite(lg).all()

    st = FastMLPNet(in_dim=IN_DIM_V3, out_dim=BINS, h1=24, h2=16)
    with torch.inference_mode():
        t_out = st(torch.from_numpy(ax)).numpy()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "g.npz"
        save_fast_npz(st, p)
        n_out = FastMLPNumPy.load(p).forward_raw(ax)
    assert np.allclose(t_out, n_out, atol=1e-5)
    LOG.info("train_gusts_na3 SMOKE OK: in_dim=%d parity=%.2e", IN_DIM_V3, float(np.abs(t_out - n_out).max()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--phys-npz", type=Path, default=PHYS_NPZ)
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--kd-steps", type=int, default=18000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--skip-teachers", action="store_true")
    p.add_argument("--skip-kd", action="store_true")
    p.add_argument("--h1", type=int, default=160)
    p.add_argument("--h2", type=int, default=96)
    p.add_argument("--kd-wd", type=float, default=2.0e-3)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke()
        return
    cmd_all(
        args.out, args.phys_npz, args.steps, args.kd_steps, args.batch_size,
        skip_teachers=args.skip_teachers, skip_kd=args.skip_kd,
        h1=args.h1, h2=args.h2, kd_wd=args.kd_wd,
    )


if __name__ == "__main__":
    main()
