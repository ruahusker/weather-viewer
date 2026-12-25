"""Smoke tests for CeilingResNet-v2 outputs, companion verification, and forecasting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import companions
from pipeline.plains.ceiling import CAP, N_INPUTS
from pipeline.plains.conditions import CeilingCompanion
from pipeline.plains.train_ceiling_v2 import N_CLASSES, CeilingResNet, _save_member


class TestCeilingV2(unittest.TestCase):
    def test_forward_shape_finite_and_probs_sum_to_one(self) -> None:
        net = CeilingResNet(in_dim=N_INPUTS, dim=64, blocks=2, dropout=0.1).eval()
        x = torch.randn(16, N_INPUTS)
        with torch.inference_mode():
            logits = net(x)
            probs = logits.softmax(dim=1)
        self.assertEqual(tuple(logits.shape), (16, N_CLASSES))
        self.assertTrue(torch.isfinite(probs).all())
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(16), atol=1e-5, rtol=1e-5)

    def test_ceiling_companion_check_and_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"parent"}')
            parent_sha = companions.digest(parent / "manifest.json")

            bundle = root / "fart-ceil-test"
            bundle.mkdir()
            files = {}
            for i in (1, 2, 3):
                net = CeilingResNet(in_dim=N_INPUTS, dim=32, blocks=1, dropout=0.0).eval()
                _save_member(net, bundle / f"ceil-{i}.pt", {"member": i})
                files[f"ceil-{i}.pt"] = companions.digest(bundle / f"ceil-{i}.pt")

            report = {
                "approved": True,
                "last_valid": 499000,
                "parent": parent_sha,
                "files": dict(files),
                "gate_checks": {"nll_lower": True},
            }
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest = {
                "version": bundle.name,
                "kind": "ceiling",
                "parent": parent_sha,
                "files": {**files, "verification.json": companions.digest(bundle / "verification.json")},
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(bundle / "manifest.json")

            info, checked = companions.check(bundle, "ceiling", parent, pin, now=500000)
            self.assertEqual(info["kind"], "ceiling")

            # Tampered gate check must fail verification.
            bad_report = dict(report, gate_checks={"nll_lower": False})
            (bundle / "verification.json").write_text(json.dumps(bad_report))
            manifest["files"]["verification.json"] = companions.digest(bundle / "verification.json")
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            bad_pin = companions.digest(bundle / "manifest.json")
            with self.assertRaises(ValueError):
                companions.check(bundle, "ceiling", parent, bad_pin, now=500000)

            # Forecast output must be finite and within [0, CAP].
            comp = CeilingCompanion(bundle, info, checked)
            rng = np.random.default_rng(31)
            weather = rng.uniform(0.0, 20.0, size=(12, 18)).astype(np.float32)
            elev = rng.uniform(0.0, 2500.0, size=12).astype(np.float32)
            out = comp.forecast(500006, 6, weather, elev)
            self.assertEqual(out.shape, (12,))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.all((out >= 0.0) & (out <= CAP)))


if __name__ == "__main__":
    unittest.main()
