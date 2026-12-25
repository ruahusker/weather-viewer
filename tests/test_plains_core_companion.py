"""Tests for CoreEnsembleCompanion verification rules and exact Forecaster-style blending."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains import companions
from pipeline.plains.conditions import blend_core_series


class TestCoreCompanion(unittest.TestCase):
    def test_blend_core_series_preserves_f00_and_variance(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.uniform(1.0, 20.0, size=(1, 4, 8, 18)).astype(np.float32)
        v3 = rng.uniform(1.0, 20.0, size=(1, 4, 8, 18)).astype(np.float32)
        for arr in (base, v3):
            arr[..., 1] = np.minimum(arr[..., 0], arr[..., 1])
            arr[..., 4] = np.maximum(np.hypot(arr[..., 2], arr[..., 3]), arr[..., 4])
            arr[..., 5] = np.maximum(arr[..., 4], arr[..., 5])
            arr[..., 10] = np.clip(arr[..., 10], 0.0, 1.0)
            arr[..., 11] = np.clip(arr[..., 11], 0.01, 4.0)
            arr[..., 12:] = np.clip(arr[..., 12:], 0.0, 1.0)
            arr[..., 17] = np.maximum(arr[..., 10], arr[..., 17])

        w = np.array([0.0, 0.35, 0.50, 0.65], dtype=np.float32)
        out = blend_core_series(base, v3, w)
        self.assertEqual(out.shape, base.shape)
        self.assertTrue(np.isfinite(out).all())
        # F00 must be identical to base[:, 0].
        np.testing.assert_array_equal(out[:, 0], base[:, 0])
        # Second-moment variance law: var_mix >= w*var_b + (1-w)*var_a
        mu_a, s_a = base[0, 2, :, 0], base[0, 2, :, 9]
        mu_b, s_b = v3[0, 2, :, 0], v3[0, 2, :, 9]
        exp_var = 0.5 * (s_a**2 + mu_a**2) + 0.5 * (s_b**2 + mu_b**2) - (0.5 * (mu_a + mu_b)) ** 2
        np.testing.assert_allclose(out[0, 2, :, 9], np.sqrt(exp_var), atol=1e-4, rtol=1e-4)

    def test_core6_companion_check_valid_and_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"parent"}')
            psha = companions.digest(parent / "manifest.json")

            bundle = root / "fart-core6-test"
            bundle.mkdir()
            for name in ("member-1.pt", "member-2.pt", "member-3.pt"):
                (bundle / name).write_bytes(b"stub")
            np.save(bundle / "normals.npy", np.zeros((2, 2), dtype=np.float32))
            blend = {
                "weights_by_band": {
                    "1-3": 0.35, "4-12": 0.35, "13-24": 0.50,
                    "25-36": 0.65, "37-48": 0.65, "49-60": 0.65,
                },
                "anchor_weight": 0.525,
            }
            (bundle / "blend.json").write_text(json.dumps(blend))
            files = {k: companions.digest(bundle / k) for k in companions.EXTRA_FILES["core6"]}
            report = {
                "approved": True, "last_valid": 499000, "parent": psha,
                "files": files, "blend": blend, "gate_checks": {"ok": True},
            }
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest = {
                "version": bundle.name, "kind": "core6", "parent": psha,
                "files": {**files, "verification.json": companions.digest(bundle / "verification.json")},
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(bundle / "manifest.json")
            info, _ = companions.check(bundle, "core6", parent, pin, now=500000)
            self.assertEqual(info["kind"], "core6")

            # Tampered weight > 1.0 must raise ValueError.
            bad_blend = {"weights_by_band": dict(blend["weights_by_band"], **{"49-60": 1.5})}
            (bundle / "blend.json").write_text(json.dumps(bad_blend))
            files["blend.json"] = companions.digest(bundle / "blend.json")
            report.update(files=files, blend=bad_blend)
            (bundle / "verification.json").write_text(json.dumps(report))
            manifest["files"] = {**files, "verification.json": companions.digest(bundle / "verification.json")}
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            bad_pin = companions.digest(bundle / "manifest.json")
            with self.assertRaises(ValueError):
                companions.check(bundle, "core6", parent, bad_pin, now=500000)


if __name__ == "__main__":
    unittest.main()
