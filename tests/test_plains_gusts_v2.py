"""Smoke tests for GustResNet-v2 feature augmentation and probability outputs."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pipeline.plains import companions
from pipeline.plains.conditions import GustCompanion
from pipeline.plains.gusts import BINS, IDENTITY, PRODUCTS, GustModel, GustNet
from pipeline.plains.precip_cases import WIDTH
from pipeline.plains.train_gusts_v2 import EXTRA_FEATURES, GustResNet, _save_member, augment_features


class TestGustsV2(unittest.TestCase):
    def test_augment_features_shape_and_finite(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(scale=5.0, size=(32, WIDTH)).astype(np.float32)
        x[:, 4] = np.abs(x[:, 4])  # speed mph
        x[:, 5] = x[:, 4] + np.abs(rng.normal(scale=3.0, size=32)).astype(np.float32)
        x[:, 25] = rng.integers(1, 61, size=32).astype(np.float32)
        aug = augment_features(x)
        self.assertEqual(aug.shape, (32, WIDTH + EXTRA_FEATURES))
        self.assertTrue(np.isfinite(aug).all())

    def test_gust_resnet_forward_and_probabilities_sum_to_one(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(scale=4.0, size=(16, WIDTH)).astype(np.float32)
        x[:, 4] = np.abs(x[:, 4]) + 1.0
        x[:, 5] = x[:, 4] + 3.0
        x[:, 25] = np.linspace(1, 60, 16, dtype=np.float32)
        aug = augment_features(x)

        net = GustResNet(WIDTH, dim=64, blocks=2, dropout=0.1).eval()
        with torch.inference_mode():
            logits = net(torch.from_numpy(x), torch.from_numpy(aug))
            probs = logits.softmax(dim=1)
        self.assertEqual(tuple(logits.shape), (16, BINS))
        self.assertTrue(torch.isfinite(probs).all())
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(16), atol=1e-5, rtol=1e-5)

    def test_gust_companion_check_and_predict_bands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"parent"}')
            parent_sha = companions.digest(parent / "manifest.json")

            bundle = root / "fart-gust-test"
            bundle.mkdir()
            files = {}
            for i in (1, 2, 3):
                net = GustResNet(WIDTH, dim=32, blocks=1, dropout=0.0).eval()
                _save_member(net, bundle / f"gust-{i}.pt", {"member": i})
                files[f"gust-{i}.pt"] = companions.digest(bundle / f"gust-{i}.pt")

            cal = {
                "weights_by_band": {"1-3": 1.0, "4-12": 1.0, "13-24": 0.5, "25-60": 0.0},
                "tails_by_band": {k: IDENTITY.tolist() for k in ("1-3", "4-12", "13-24", "25-60")},
            }
            (bundle / "calibration_v21.json").write_text(json.dumps(cal))
            files["calibration_v21.json"] = companions.digest(bundle / "calibration_v21.json")

            report = {
                "approved": True,
                "last_valid": 499000,
                "parent": parent_sha,
                "files": dict(files),
                "calibration": cal,
                "gate_checks": {"all_ok": True},
            }
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest_files = {**files, "verification.json": companions.digest(bundle / "verification.json")}
            manifest = {
                "version": bundle.name,
                "kind": "gusts",
                "parent": parent_sha,
                "files": manifest_files,
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(bundle / "manifest.json")

            info, checked = companions.check(bundle, "gusts", parent, pin, now=500000)
            self.assertEqual(info["kind"], "gusts")
            self.assertTrue(checked["approved"])

            # Tampered calibration must fail verification.
            bad = dict(report, calibration={"weights_by_band": {"1-3": 0.0}, "tails_by_band": {}})
            (bundle / "verification.json").write_text(json.dumps(bad))
            manifest["files"]["verification.json"] = companions.digest(bundle / "verification.json")
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            bad_pin = companions.digest(bundle / "manifest.json")
            with self.assertRaises(ValueError):
                companions.check(bundle, "gusts", parent, bad_pin, now=500000)

            # Verify forward pass across w=1.0, w=0.5, w=0.0 bands.
            comp = GustCompanion(bundle, info, checked)
            base_net = GustNet(WIDTH, hidden=16).eval()
            base_model = GustModel(base_net, {"products": list(PRODUCTS)})
            rng = np.random.default_rng(31)
            x = rng.normal(scale=2.0, size=(8, WIDTH)).astype(np.float32)
            x[:, 4] = 10.0
            x[:, 5] = 18.0
            x[:, 25] = np.array([1, 2, 6, 12, 18, 24, 30, 48], dtype=np.float32)
            out = comp.maps(x, base_model)
            ref = base_model.maps(x)
            self.assertEqual(set(out.keys()), set(PRODUCTS))
            for k in PRODUCTS:
                self.assertTrue(np.isfinite(out[k]).all())
                np.testing.assert_allclose(out[k][6:], ref[k][6:], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
