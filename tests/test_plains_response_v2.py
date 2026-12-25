"""Smoke tests for SurfaceResNet-v2 feature augmentation and physical bounds."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import companions
from pipeline.plains.conditions import SurfaceResponseCompanion
from pipeline.plains.coverage import HORIZON
from pipeline.plains.precip_cases import WIDTH
from pipeline.plains.surface_response import CAP
from pipeline.plains.train_response_v2 import IN_DIM, SurfaceResNet, _save_member, aug_features


class TestSurfaceResponseV2(unittest.TestCase):
    def test_aug_features_shape_and_finite(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.normal(scale=4.0, size=(24, WIDTH)).astype(np.float32)
        x[:, 25] = rng.integers(1, 61, size=24).astype(np.float32)
        z = aug_features(x)
        self.assertEqual(z.shape, (24, IN_DIM))
        self.assertTrue(np.isfinite(z).all())

    def test_output_bounded_strictly_within_cap(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.normal(scale=12.0, size=(16, WIDTH)).astype(np.float32)
        x[:, 25] = np.linspace(1, 60, 16, dtype=np.float32)
        z = torch.from_numpy(aug_features(x))
        net = SurfaceResNet(IN_DIM, dim=64, blocks=2, dropout=0.1).eval()
        with torch.inference_mode():
            delta = net(z).numpy()
        self.assertEqual(delta.shape, (16, len(CAP)))
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(np.abs(delta) <= CAP[None, :] + 1e-6))

    def test_residual_companion_check_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"parent"}')
            parent_sha = companions.digest(parent / "manifest.json")

            bundle = root / "fart-resp-test"
            bundle.mkdir()
            files = {}
            for i in (1, 2, 3):
                net = SurfaceResNet(IN_DIM, dim=32, blocks=1, dropout=0.0).eval()
                _save_member(net, bundle / f"resp-{i}.pt", {"member": i})
                files[f"resp-{i}.pt"] = companions.digest(bundle / f"resp-{i}.pt")

            gain = np.zeros((HORIZON + 1, len(CAP)), dtype=np.float32)
            gain[6] = np.array([0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0], dtype=np.float32)
            np.save(bundle / "gain.npy", gain)
            files["gain.npy"] = companions.digest(bundle / "gain.npy")

            report = {
                "approved": True,
                "last_valid": 499000,
                "parent": parent_sha,
                "files": dict(files),
                "gate_checks": {"ok": True},
            }
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest = {
                "version": bundle.name,
                "kind": "residual",
                "parent": parent_sha,
                "files": {**files, "verification.json": companions.digest(bundle / "verification.json")},
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(bundle / "manifest.json")

            info, checked = companions.check(bundle, "residual", parent, pin, now=500000)
            self.assertEqual(info["kind"], "residual")

            # Tampered asymmetric wind gain must fail verification.
            bad_gain = gain.copy()
            bad_gain[6, 2] = 0.25
            np.save(bundle / "gain.npy", bad_gain)
            bad_files = dict(files, **{"gain.npy": companions.digest(bundle / "gain.npy")})
            bad_report = dict(report, files=bad_files)
            (bundle / "verification.json").write_text(json.dumps(bad_report))
            manifest["files"] = {**bad_files, "verification.json": companions.digest(bundle / "verification.json")}
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            bad_pin = companions.digest(bundle / "manifest.json")
            with self.assertRaises(ValueError):
                companions.check(bundle, "residual", parent, bad_pin, now=500000)

            # Restore valid gain & test apply().
            np.save(bundle / "gain.npy", gain)
            comp = SurfaceResponseCompanion(bundle, info, checked)
            rng = np.random.default_rng(29)
            x = rng.normal(scale=2.0, size=(8, WIDTH)).astype(np.float32)
            base = rng.uniform(5.0, 25.0, size=(8, 18)).astype(np.float32)
            x[:, 25] = 1.0
            np.testing.assert_allclose(comp.apply(1, base, x), base, atol=1e-6)
            x[:, 25] = 6.0
            out = comp.apply(6, base, x)
            self.assertEqual(out.shape, base.shape)
            self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
