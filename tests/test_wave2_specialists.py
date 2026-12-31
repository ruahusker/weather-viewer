"""Unit and fail-closed verification tests for Wave 2 3D-fed QPF & Gust specialists."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pipeline.plains import companions, echo_scores, wet_release
from pipeline.plains.conditions import Conditions, GustNA3FastCompanion, QPFNA3FastCompanion
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.plains_v8 import KNOT_LEADS_V8
from pipeline.plains.qpf_na3 import NA3_PHYS_DIM, QPF_NA3_FEATURES
from pipeline.plains.refl_gen_v3 import KNOT_LEADS_PHYS_V3, interp_phys_knots

ROOT = Path("data/plains/conus")
BASE_RELEASE = ROOT / "releases" / "fart-conus-v2a"
QPF_NA3_RELEASE = ROOT / "releases" / "fart-qpf-na3-v2"
GUST_NA3_RELEASE = ROOT / "releases" / "fart-gust-na3-v3"
CORE21_RELEASE = ROOT / "releases" / "fart-core21-v1"
RESP_FAST_RELEASE = ROOT / "releases" / "fart-response-fast-v1"
TERRAIN_RELEASE = ROOT / "releases" / "fart-terrain-v2b"
WET_RELEASE = ROOT / "releases" / "fart-wet-day-v1"


class Wave2SpecialistsTest(unittest.TestCase):
    def test_echo_scores_dependencies_untouched(self) -> None:
        ch = set(subprocess.check_output(["git", "diff", "--name-only"]).decode().splitlines())
        deps = {f"pipeline/plains/{d}.py" for d in echo_scores.DEPENDENCIES}
        self.assertEqual(sorted(ch & deps), [])

    def test_k23_subset_of_k35_exact(self) -> None:
        k23_idx = [KNOT_LEADS_PHYS_V3.index(h) for h in KNOT_LEADS_V8]
        self.assertEqual([KNOT_LEADS_PHYS_V3[i] for i in k23_idx], list(KNOT_LEADS_V8))
        traj = np.stack([np.full((14, 2, 2), float(h), dtype=np.float16) for h in KNOT_LEADS_PHYS_V3], axis=0)
        for h in (0, 1, 5, 12, 18, 21, 24, 60, 66):
            self.assertTrue(np.allclose(interp_phys_knots(traj, KNOT_LEADS_PHYS_V3, float(h)), float(h)))

    def test_qpf_na3_companion_and_fallback(self) -> None:
        if not QPF_NA3_RELEASE.is_dir():
            self.skipTest("fart-qpf-na3-v2 not packaged")
        sha = companions.digest(QPF_NA3_RELEASE / "manifest.json")
        info, report = companions.check(QPF_NA3_RELEASE, "qpf_na3_fast", BASE_RELEASE, sha, 500000)
        comp = QPFNA3FastCompanion(QPF_NA3_RELEASE, info, report)

        rng = np.random.default_rng(7)
        x = rng.normal(size=(64, 87)).astype(np.float32)
        prior = np.clip(rng.uniform(0.0, 0.5, size=(64, 5)), 0.0, 10.0).astype(np.float32)
        phys = rng.normal(size=(64, NA3_PHYS_DIM)).astype(np.float32)

        r1, dist1 = comp.distribution(x, prior, phys=phys)
        r2 = comp.predict(x, prior, phys=phys)
        self.assertTrue(np.allclose(r1, r2, atol=1e-6))
        self.assertEqual(dist1.shape, (64, 3))
        self.assertTrue(np.isfinite(r1).all() and np.isfinite(dist1).all())

        # Graceful zero-fallback when phys is None
        rz = comp.predict(x, prior, phys=None)
        r0 = comp.predict(x, prior, phys=np.zeros_like(phys))
        self.assertTrue(np.allclose(rz, r0, atol=1e-6))

    def test_qpf_na3_tamper_fails_closed(self) -> None:
        if not QPF_NA3_RELEASE.is_dir():
            self.skipTest("fart-qpf-na3-v2 not packaged")
        sha = companions.digest(QPF_NA3_RELEASE / "manifest.json")
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "fart-qpf-na3-v2"
            shutil.copytree(QPF_NA3_RELEASE, fake)
            cal_p = fake / "calibration_na3_v2.json"
            cal = json.loads(cal_p.read_text())
            cal["scale_factor"] = 99.0
            cal_p.write_text(json.dumps(cal))
            with self.assertRaises(ValueError):
                companions.check(fake, "qpf_na3_fast", BASE_RELEASE, sha, 500000)

    def test_gust_na3_companion_fallback_and_tamper(self) -> None:
        if not GUST_NA3_RELEASE.is_dir():
            self.skipTest("fart-gust-na3-v3 not packaged")
        sha = companions.digest(GUST_NA3_RELEASE / "manifest.json")
        info, report = companions.check(GUST_NA3_RELEASE, "gusts_na3_fast", BASE_RELEASE, sha, 500000)
        comp = GustNA3FastCompanion(GUST_NA3_RELEASE, info, report)

        rng = np.random.default_rng(11)
        x = rng.normal(size=(64, 87)).astype(np.float32)
        x[:, 4] = 10.0
        x[:, 5] = 18.0
        x[:, 25] = np.tile(np.array([1, 6, 18, 36], dtype=np.float32), 16)
        phys = rng.normal(size=(64, NA3_PHYS_DIM)).astype(np.float32)

        out = comp.maps(x, phys=phys)
        self.assertTrue(len(out) >= 4)
        self.assertTrue(all(np.isfinite(v).all() for v in out.values()))

        # Graceful zero-fallback when phys is None
        oz = comp.predict(x, phys=None)
        o0 = comp.predict(x, phys=np.zeros_like(phys))
        self.assertTrue(np.allclose(oz, o0, atol=1e-6))

        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "fart-gust-na3-v3"
            shutil.copytree(GUST_NA3_RELEASE, fake)
            cal_p = fake / "calibration_na3_v3.json"
            cal = json.loads(cal_p.read_text())
            cal["tails_by_band"]["1-3"] = [[99.0, 1.0], [0.0, 1.0]]
            cal_p.write_text(json.dumps(cal))
            with self.assertRaises(ValueError):
                companions.check(fake, "gusts_na3_fast", BASE_RELEASE, sha, 500000)

    def test_wet_release_accepts_core21_and_qpf_na3_only_with_valid_pins(self) -> None:
        if not (QPF_NA3_RELEASE.is_dir() and CORE21_RELEASE.is_dir()):
            self.skipTest("Missing packaged releases")
        core_cfg = (CORE21_RELEASE, {"version": "fart-core21-v1"}, {})
        qpf_cfg = (QPF_NA3_RELEASE, {"version": "fart-qpf-na3-v2"}, {})
        resp_cfg = (RESP_FAST_RELEASE, {"version": "fart-response-fast-v1"}, {})
        ter_cfg = (TERRAIN_RELEASE, {"version": "fart-terrain-v2b"}, {})
        manifest = {
            "version": "fart-conus-v2a",
            "precip": ["rain_ge010", "rain_ge050"],
            "daily": ["liquid_ge05", "liquid_ge1"],
        }
        with tempfile.TemporaryDirectory() as td:
            h = wet_release.open_history(WET_RELEASE, Path(td), manifest, core_cfg, qpf_cfg, resp_cfg, ter_cfg)
            self.assertIsNotNone(h)
            with self.assertRaises(ValueError):
                wet_release.open_history(
                    WET_RELEASE, Path(td), manifest, core_cfg,
                    (QPF_NA3_RELEASE, {"version": "fart-qpf-rogue"}, {}), resp_cfg, ter_cfg,
                )

    def test_sample_na3_phys_exceeds_shrt_max_and_matches_cv2(self) -> None:
        import cv2

        grid = NeuralAtmosV2Grid()
        rng = np.random.default_rng(42)
        phys_traj = rng.normal(size=(len(KNOT_LEADS_PHYS_V3), NA3_PHYS_DIM, grid.ny, grid.nx)).astype(np.float16)

        # 1) N = 50,000 > SHRT_MAX (32,767) — must never hit cv2.remap assertion
        pts_big = np.column_stack((
            rng.uniform(-125.0, -67.0, size=50000),
            rng.uniform(24.0, 50.0, size=50000),
        )).astype(np.float32)
        cond_big = Conditions(mock.MagicMock(), pts_big, np.zeros(50000, np.float32), mock.MagicMock())
        cond_big.set_na3_physics(phys_traj, grid, KNOT_LEADS_PHYS_V3)
        sampled_big = cond_big._sample_na3_phys_hour(12)
        self.assertIsNotNone(sampled_big)
        self.assertEqual(sampled_big.shape, (50000, NA3_PHYS_DIM))
        self.assertEqual(sampled_big.dtype, np.float32)
        self.assertTrue(np.isfinite(sampled_big).all())

        # 2) N = 1,024 — verify exact bilinear parity vs cv2.remap(INTER_LINEAR, BORDER_REPLICATE)
        pts_sm = pts_big[:1024]
        cond_sm = Conditions(mock.MagicMock(), pts_sm, np.zeros(1024, np.float32), mock.MagicMock())
        cond_sm.set_na3_physics(phys_traj, grid, KNOT_LEADS_PHYS_V3)
        got = cond_sm._sample_na3_phys_hour(19)  # fractional knot between 18 and 21
        p_interp = interp_phys_knots(phys_traj, KNOT_LEADS_PHYS_V3, 19.0)
        col, row = grid.project(pts_sm[:, 0], pts_sm[:, 1])
        mx = np.clip(col, 0.0, float(grid.nx - 1)).astype(np.float32).reshape(-1, 1)
        my = np.clip(row, 0.0, float(grid.ny - 1)).astype(np.float32).reshape(-1, 1)
        ref = np.empty_like(got)
        for ci in range(NA3_PHYS_DIM):
            src = np.ascontiguousarray(p_interp[ci], dtype=np.float32)
            ref[:, ci] = cv2.remap(src, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        self.assertLess(float(np.abs(got - ref).max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
