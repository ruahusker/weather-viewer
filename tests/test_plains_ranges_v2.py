"""Smoke tests for RangesResNet-v2 outputs, positivity, companion check, and fields."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import companions
from pipeline.plains.conditions import RangesCompanion
from pipeline.plains.ranges import FIELDS
from pipeline.plains.train_ranges_v2 import IN_DIM, OUT_DIM, RangesResNet, _save_member


class TestRangesV2(unittest.TestCase):
    def test_forward_shape_positive_and_finite(self) -> None:
        net = RangesResNet(in_dim=IN_DIM, dim=64, blocks=2, dropout=0.1).eval()
        x = torch.randn(16, IN_DIM)
        with torch.inference_mode():
            out = net(x)
        self.assertEqual(tuple(out.shape), (16, OUT_DIM))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(bool((out > 0).all()))

    def test_ranges_companion_check_and_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"parent"}')
            parent_sha = companions.digest(parent / "manifest.json")

            bundle = root / "fart-ranges-test"
            bundle.mkdir()
            files = {}
            for i in (1, 2, 3):
                net = RangesResNet(in_dim=IN_DIM, dim=32, blocks=1, dropout=0.0).eval()
                _save_member(net, bundle / f"ranges-{i}.pt", {"member": i})
                files[f"ranges-{i}.pt"] = companions.digest(bundle / f"ranges-{i}.pt")

            gain = np.array([0.95, 0.96, 0.97], dtype=np.float32)
            np.save(bundle / "gain.npy", gain)
            files["gain.npy"] = companions.digest(bundle / "gain.npy")

            report = {
                "approved": True,
                "last_valid": 499000,
                "parent": parent_sha,
                "files": dict(files),
                "gate_checks": {"interval_score_lower": True},
            }
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest = {
                "version": bundle.name,
                "kind": "ranges",
                "parent": parent_sha,
                "files": {**files, "verification.json": companions.digest(bundle / "verification.json")},
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(bundle / "manifest.json")

            info, checked = companions.check(bundle, "ranges", parent, pin, now=500000)
            self.assertEqual(info["kind"], "ranges")

            # Tampered out-of-range gain must fail verification.
            bad_gain = np.array([2.0, 0.96, 0.97], dtype=np.float32)
            np.save(bundle / "gain.npy", bad_gain)
            bad_files = dict(files, **{"gain.npy": companions.digest(bundle / "gain.npy")})
            bad_report = dict(report, files=bad_files)
            (bundle / "verification.json").write_text(json.dumps(bad_report))
            manifest["files"] = {**bad_files, "verification.json": companions.digest(bundle / "verification.json")}
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            bad_pin = companions.digest(bundle / "manifest.json")
            with self.assertRaises(ValueError):
                companions.check(bundle, "ranges", parent, bad_pin, now=500000)

            # Restore valid gain & test fields().
            np.save(bundle / "gain.npy", gain)
            comp = RangesCompanion(bundle, info, checked)
            rng = np.random.default_rng(43)
            points = rng.uniform(-1.0, 1.0, size=(12, 3)).astype(np.float32)
            early = rng.uniform(0.0, 20.0, size=(12, 9)).astype(np.float32)
            base = rng.uniform(1.0, 20.0, size=(12, 18)).astype(np.float32)
            weather = base.copy()
            weather[:, 1] = np.minimum(weather[:, 0], weather[:, 1])
            out = comp.fields(500006, 6, points, early, base, weather)
            self.assertEqual(set(out.keys()), {f"{name}_p{q}" for name in FIELDS for q in (10, 90)})
            for name in FIELDS:
                lo, hi = out[f"{name}_p10"], out[f"{name}_p90"]
                self.assertEqual(lo.shape, (12,))
                self.assertEqual(hi.shape, (12,))
                self.assertTrue(np.isfinite(lo).all() and np.isfinite(hi).all())
                self.assertTrue(np.all(lo <= hi))


if __name__ == "__main__":
    unittest.main()
