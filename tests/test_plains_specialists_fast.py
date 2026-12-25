"""Tests for FastMLPNumPy exact equivalence and all 5 zero-PyTorch *_fast companions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import companions, gusts as gusts_mod, ranges as ranges_mod, surface_response as sr_mod
from pipeline.plains.ceiling import CAP as CEIL_CAP, N_INPUTS as CEIL_IN
from pipeline.plains.conditions import (
    CeilingFastCompanion,
    GustFastCompanion,
    QPFFastCompanion,
    RangesFastCompanion,
    SurfaceResponseFastCompanion,
)
from pipeline.plains.coverage import HORIZON
from pipeline.plains.distill_qpf_fast import QPFStudentNet, save_student_npz
from pipeline.plains.distill_specialists_fast import (
    FastMLPNet,
    FastMLPNumPy,
    _gust_prior_np,
    _gust_prior_torch,
    _softmax_np,
    save_fast_npz,
)
from pipeline.plains.precip_cases import WIDTH
from pipeline.plains.qpf_dist import DEFAULT_FEATURES, DEFAULT_PRIORS
from pipeline.plains.train_ceiling_v2 import N_CLASSES as CEIL_CLASSES
from pipeline.plains.train_gusts_v2 import EXTRA_FEATURES as GUST_EXTRA
from pipeline.plains.train_ranges_v2 import IN_DIM as RANGE_IN, OUT_DIM as RANGE_OUT
from pipeline.plains.train_response_v2 import IN_DIM as RESP_IN


def _make_parent(root: Path) -> tuple[Path, str]:
    parent = root / "parent"
    parent.mkdir()
    (parent / "manifest.json").write_text('{"version":"parent"}')
    return parent, companions.digest(parent / "manifest.json")


def _seal(bundle: Path, kind: str, parent_sha: str, files: dict[str, str], report: dict) -> str:
    (bundle / "verification.json").write_text(json.dumps(report))
    manifest = {
        "version": bundle.name,
        "kind": kind,
        "parent": parent_sha,
        "files": {**files, "verification.json": companions.digest(bundle / "verification.json")},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    return companions.digest(bundle / "manifest.json")


class TestSpecialistsFast(unittest.TestCase):
    def test_fast_mlp_matches_pytorch_all_transforms(self) -> None:
        torch.manual_seed(99)
        rng = np.random.default_rng(100)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Ceiling softmax
            net = FastMLPNet(CEIL_IN, CEIL_CLASSES, h1=80, h2=48, clamp_lo=-6.0, clamp_hi=6.0).eval()
            x = rng.normal(size=(32, CEIL_IN)).astype(np.float32)
            save_fast_npz(net, root / "ceil.npz")
            with torch.inference_mode():
                pt = net(torch.from_numpy(x)).softmax(dim=-1).numpy()
            np_out = _softmax_np(FastMLPNumPy.load(root / "ceil.npz").forward_raw(x))
            np.testing.assert_allclose(np_out, pt, atol=1e-5, rtol=1e-5)

            # 2. Ranges exp(1.1 * tanh)
            net_r = FastMLPNet(RANGE_IN, RANGE_OUT, h1=80, h2=48, clamp_lo=-5.0, clamp_hi=5.0).eval()
            xr = rng.normal(size=(32, RANGE_IN)).astype(np.float32)
            save_fast_npz(net_r, root / "ranges.npz")
            with torch.inference_mode():
                ptr = torch.exp(1.1 * torch.tanh(net_r(torch.from_numpy(xr)))).numpy()
            npr = np.exp(1.1 * np.tanh(FastMLPNumPy.load(root / "ranges.npz").forward_raw(xr)))
            np.testing.assert_allclose(npr, ptr, atol=1e-5, rtol=1e-5)

            # 3. Residual CAP * tanh(raw / CAP)
            net_s = FastMLPNet(RESP_IN, len(sr_mod.CAP), h1=80, h2=48, clamp_lo=-5.0, clamp_hi=5.0).eval()
            xs = rng.normal(size=(32, RESP_IN)).astype(np.float32)
            save_fast_npz(net_s, root / "resp.npz")
            cap_t = torch.from_numpy(sr_mod.CAP.copy())
            with torch.inference_mode():
                pts = (torch.tanh(net_s(torch.from_numpy(xs)) / cap_t) * cap_t).numpy()
            nps = np.tanh(FastMLPNumPy.load(root / "resp.npz").forward_raw(xs) / sr_mod.CAP) * sr_mod.CAP
            np.testing.assert_allclose(nps, pts, atol=1e-5, rtol=1e-5)

            # 4. Gust pdf with Student-t prior
            net_g = FastMLPNet(WIDTH + GUST_EXTRA, gusts_mod.BINS, h1=80, h2=48, clamp_lo=-6.0, clamp_hi=6.0).eval()
            raw_x = rng.uniform(0.0, 20.0, size=(32, WIDTH)).astype(np.float32)
            raw_x[:, 25] = 6.0
            aug_x = rng.normal(size=(32, WIDTH + GUST_EXTRA)).astype(np.float32)
            save_fast_npz(net_g, root / "gust.npz")
            bins = torch.arange(gusts_mod.BINS, dtype=torch.float32)
            with torch.inference_mode():
                ptg = (net_g(torch.from_numpy(aug_x)) + _gust_prior_torch(torch.from_numpy(raw_x), bins)).softmax(dim=-1).numpy()
            npg = _softmax_np(FastMLPNumPy.load(root / "gust.npz").forward_raw(aug_x) + _gust_prior_np(raw_x))
            np.testing.assert_allclose(npg, ptg, atol=1e-5, rtol=1e-5)

    def test_all_five_fast_companions_check_and_run(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent, psha = _make_parent(root)

            # QPF fast
            bq = root / "fart-qpf-fast-test"
            bq.mkdir()
            save_student_npz(QPFStudentNet(DEFAULT_FEATURES, DEFAULT_PRIORS, 80, 48).eval(), bq / "qpf_student.npz")
            cal_q = {"soft_lo": 0.06, "soft_hi": 0.12, "scale_factor": 1.60}
            (bq / "calibration_fast_v1.json").write_text(json.dumps(cal_q))
            fq = {k: companions.digest(bq / k) for k in ("qpf_student.npz", "calibration_fast_v1.json")}
            pin_q = _seal(bq, "qpf_fast", psha, fq, {
                "approved": True, "last_valid": 499000, "parent": psha, "files": fq,
                "gate_checks": {"ok": True}, "p_wet_brier_delta": 0.0, "calibration": cal_q,
            })
            iq, rq = companions.check(bq, "qpf_fast", parent, pin_q, now=500000)
            cq = QPFFastCompanion(bq, iq, rq)
            qout = cq.predict(rng.normal(size=(16, DEFAULT_FEATURES)).astype(np.float32), rng.uniform(0, 1, size=(16, DEFAULT_PRIORS)).astype(np.float32))
            self.assertEqual(qout.shape, (16,))
            self.assertTrue(np.isfinite(qout).all() and np.all((qout >= 0) & (qout <= 8)))

            # Gust fast
            bg = root / "fart-gust-fast-test"
            bg.mkdir()
            save_fast_npz(FastMLPNet(WIDTH + GUST_EXTRA, gusts_mod.BINS, 80, 48).eval(), bg / "gust_student.npz")
            cal_g = {"tails_by_band": {b: gusts_mod.IDENTITY.tolist() for b in ("1-3", "4-12", "13-24", "25-60")}}
            (bg / "calibration_fast_v1.json").write_text(json.dumps(cal_g))
            fg = {k: companions.digest(bg / k) for k in ("gust_student.npz", "calibration_fast_v1.json")}
            pin_g = _seal(bg, "gusts_fast", psha, fg, {
                "approved": True, "last_valid": 499000, "parent": psha, "files": fg,
                "gate_checks": {"ok": True}, "calibration": cal_g,
            })
            ig, rg = companions.check(bg, "gusts_fast", parent, pin_g, now=500000)
            cg = GustFastCompanion(bg, ig, rg)
            gx = rng.uniform(0.0, 20.0, size=(16, WIDTH)).astype(np.float32)
            gx[:, 25] = 6.0
            gout = cg.predict(gx)
            self.assertEqual(gout.shape, (16, len(gusts_mod.PRODUCTS)))
            self.assertTrue(np.isfinite(gout).all())

            # Residual fast
            br = root / "fart-resp-fast-test"
            br.mkdir()
            save_fast_npz(FastMLPNet(RESP_IN, len(sr_mod.CAP), 80, 48, -5.0, 5.0).eval(), br / "resp_student.npz")
            gain_r = np.zeros((HORIZON + 1, len(sr_mod.CAP)), dtype=np.float32)
            gain_r[6] = np.array([0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0], dtype=np.float32)
            np.save(br / "gain.npy", gain_r)
            fr = {k: companions.digest(br / k) for k in ("resp_student.npz", "gain.npy")}
            pin_r = _seal(br, "residual_fast", psha, fr, {
                "approved": True, "last_valid": 499000, "parent": psha, "files": fr, "gate_checks": {"ok": True},
            })
            ir, rr = companions.check(br, "residual_fast", parent, pin_r, now=500000)
            cr = SurfaceResponseFastCompanion(br, ir, rr)
            base18 = rng.uniform(5.0, 25.0, size=(16, 18)).astype(np.float32)
            rout = cr.apply(6, base18, gx)
            self.assertEqual(rout.shape, base18.shape)
            self.assertTrue(np.isfinite(rout).all())

            # Ceiling fast
            bc = root / "fart-ceil-fast-test"
            bc.mkdir()
            save_fast_npz(FastMLPNet(CEIL_IN, CEIL_CLASSES, 80, 48).eval(), bc / "ceil_student.npz")
            fc = {"ceil_student.npz": companions.digest(bc / "ceil_student.npz")}
            pin_c = _seal(bc, "ceiling_fast", psha, fc, {
                "approved": True, "last_valid": 499000, "parent": psha, "files": fc, "gate_checks": {"ok": True},
            })
            ic, rc = companions.check(bc, "ceiling_fast", parent, pin_c, now=500000)
            cc = CeilingFastCompanion(bc, ic, rc)
            cout = cc.forecast(500006, 6, base18, rng.uniform(0, 2000, size=16).astype(np.float32))
            self.assertEqual(cout.shape, (16,))
            self.assertTrue(np.isfinite(cout).all() and np.all((cout >= 0) & (cout <= CEIL_CAP)))

            # Ranges fast
            bn = root / "fart-ranges-fast-test"
            bn.mkdir()
            save_fast_npz(FastMLPNet(RANGE_IN, RANGE_OUT, 80, 48, -5.0, 5.0).eval(), bn / "ranges_student.npz")
            np.save(bn / "gain.npy", np.array([0.95, 0.96, 0.97], dtype=np.float32))
            fn = {k: companions.digest(bn / k) for k in ("ranges_student.npz", "gain.npy")}
            pin_n = _seal(bn, "ranges_fast", psha, fn, {
                "approved": True, "last_valid": 499000, "parent": psha, "files": fn, "gate_checks": {"ok": True},
            })
            in_, rn = companions.check(bn, "ranges_fast", parent, pin_n, now=500000)
            cn = RangesFastCompanion(bn, in_, rn)
            w18 = base18.copy()
            w18[:, 1] = np.minimum(w18[:, 0], w18[:, 1])
            nout = cn.fields(500006, 6, rng.uniform(-1, 1, size=(16, 3)).astype(np.float32), rng.uniform(0, 20, size=(16, 9)).astype(np.float32), base18, w18)
            self.assertEqual(set(nout.keys()), {f"{name}_p{q}" for name in ranges_mod.FIELDS for q in (10, 90)})
            for name in ranges_mod.FIELDS:
                self.assertTrue(np.all(nout[f"{name}_p10"] <= nout[f"{name}_p90"]))


if __name__ == "__main__":
    unittest.main()
