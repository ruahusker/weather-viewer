"""Unit tests for the verified 8-member AirNet-v2 companion (kind='air_v2')."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

os.environ.setdefault("WX_PLAINS_DOMAIN", "conus")
os.environ.setdefault("WX_PLAINS_EXTENDED", "1")

from pipeline.plains import air, companions, conditions  # noqa: E402
from pipeline.plains.records import LAGS, UPPER_LAGS, UPPER_STEPS, Window  # noqa: E402
from pipeline.plains.training import site_signature  # noqa: E402


def _make_dummy_air_model(width: int = 24, gradients: bool = True, steering: bool = True) -> air.AirNet:
    torch.manual_seed(0)
    return air.AirNet(width=width, dropout=0.0, gradients=gradients, steering=steering).eval()


def _make_dummy_window() -> Window:
    from pipeline.plains.archive import catalog
    from pipeline.plains.network import NS

    sites = catalog()
    n_surf = len(sites["surface"])
    n_ball = len(sites["balloons"])
    rng = np.random.default_rng(7)
    surf = rng.normal(0, 1, size=(1, len(LAGS), n_surf, NS)).astype(np.float32)
    upper = np.zeros((1, len(UPPER_LAGS), n_ball, air.LEVELS, air.WIDTH), dtype=np.float32)
    upper[..., 0] = 5.0
    upper[..., 1] = -2.0
    upper[..., 4] = np.array([800, 1500, 3000, 5600, 7200, 9200, 10500, 12000], dtype=np.float32)
    return Window(hours=np.array([495000], dtype=np.int64), surface=surf, upper=upper)


def _make_dummy_anchors(n_ball: int) -> np.ndarray:
    a = np.zeros((1, len(UPPER_STEPS), n_ball, air.LEVELS, air.WIDTH), dtype=np.float32)
    a[..., 0] = 5.0
    a[..., 1] = -3.0
    a[..., 4] = np.array([800, 1500, 3000, 5600, 7200, 9200, 10500, 12000], dtype=np.float32)
    return a


class TestAirEnsembleCompanion(unittest.TestCase):
    def test_extra_files_declared(self) -> None:
        self.assertIn("air_v2", companions.EXTRA_FILES)
        self.assertEqual(
            companions.EXTRA_FILES["air_v2"],
            ("member-1.pt", "member-2.pt", "member-3.pt", "member-4.pt", "blend.json"),
        )

    def test_predict_and_zero_weight_equivalence(self) -> None:
        from pipeline.plains.archive import catalog

        sig = site_signature()
        info_base = {
            "weights": [[0.5, 0.5, 0.5, 0.5, 0.5]] * air.LEVELS,
            "wind": [0.1] * air.LEVELS,
            "thermal": [[0.0, 0.0]] * air.LEVELS,
        }
        base_net = _make_dummy_air_model(width=16, gradients=False, steering=False)
        base_air = air.AirBlend([base_net], info_base)
        win = _make_dummy_window()
        anchors = _make_dummy_anchors(len(catalog()["balloons"]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "fart-conus-v2a"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"fart-conus-v2a"}')
            src = root / "src"
            src.mkdir()
            hashes = {}
            for k in range(1, 5):
                m = _make_dummy_air_model(width=20, gradients=True, steering=True)
                p = src / f"member-{k}.pt"
                torch.save(
                    {"info": {"inventory": sig, "version": air.VERSION, "width": 20, "dropout": 0.0, "gradients": True, "steering": True}, "weights": m.state_dict()},
                    p,
                )
                hashes[p.name] = companions.digest(p)

            for cw in ([0.0, 0.0, 0.0, 0.0, 0.0], [0.7, 0.7, 0.4, 0.4, 0.4]):
                b_path = src / "blend.json"
                b_path.write_text(json.dumps({"channel_weights": cw}))
                hashes["blend.json"] = companions.digest(b_path)
                ver = {
                    "approved": True,
                    "last_valid": 499416,
                    "parent": companions.digest(parent / "manifest.json"),
                    "files": hashes,
                    "channel_weights": cw,
                    "checks": {"ok": True},
                }
                (src / "verification.json").write_text(json.dumps(ver))
                rel_dir = root / "releases"
                rel_dir.mkdir(exist_ok=True)
                version = f"fart-air-test-{int(cw[0] * 10)}"
                with mock.patch.object(companions, "ROOT", root):
                    pin = companions.package(src, "air_v2", parent, version, 500000)
                    info, report = companions.check(rel_dir / version, "air_v2", parent, pin, 500000)
                comp = conditions.AirEnsembleCompanion(rel_dir / version, info, report)
                out = comp.predict(win, anchors, base_air)
                self.assertEqual(out.shape, anchors.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertTrue(np.all(out[..., 1] <= out[..., 0]))
                self.assertTrue(np.all(np.diff(out[..., 4], axis=-1) >= 120.0))
                if cw[0] == 0.0:
                    ref = base_air.predict(win, anchors)
                    np.testing.assert_allclose(out, ref, atol=1e-5)

    def test_real_fart_air_v3_package(self) -> None:
        from pipeline.plains.archive import catalog

        base_dir = Path("data/plains/conus/releases/fart-conus-v2a")
        pkg_dir = Path("data/plains/conus/releases/fart-air-v3")
        if not pkg_dir.is_dir():
            self.skipTest("fart-air-v3 not packaged")
        self.assertEqual(len(companions.EXTRA_FILES["air_v3"]), 9)
        pin = companions.digest(pkg_dir / "manifest.json")
        info, report = companions.check(pkg_dir, "air_v3", base_dir, pin, 500000)
        self.assertTrue(report["beats_air_v2"])
        self.assertEqual(info["kind"], "air_v3")
        comp = conditions.AirEnsembleCompanion(pkg_dir, info, report)
        self.assertEqual(len(comp.models), 8)
        base_net = _make_dummy_air_model(width=16, gradients=False, steering=False)
        info_base = {
            "weights": [[0.5, 0.5, 0.5, 0.5, 0.5]] * air.LEVELS,
            "wind": [0.1] * air.LEVELS,
            "thermal": [[0.0, 0.0]] * air.LEVELS,
        }
        base_air = air.AirBlend([base_net], info_base)
        win = _make_dummy_window()
        anchors = _make_dummy_anchors(len(catalog()["balloons"]))
        out = comp.predict(win, anchors, base_air)
        self.assertEqual(out.shape, anchors.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.all(out[..., 1] <= out[..., 0]))
        self.assertTrue(np.all(np.diff(out[..., 4], axis=-1) >= 120.0))


if __name__ == "__main__":
    unittest.main()
