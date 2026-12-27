"""Regression checks for the r21 upper-air path, fast snow and spatial training."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from pipeline.plains import companions, conditions, publish, storm_calibration_v4, storm_shadow
from pipeline.plains.distill_snow_fast import SnowStudentMLP, _export_npz
from pipeline.plains.snow_fast import SnowFast, predict_numpy
from pipeline.plains.storm_ensemble_v3 import combine, nested_cuts, select
from pipeline.plains.train_storm_unet_v3 import spatial_loss
from pipeline.plains.storm_features import WEATHER_CHANNELS
from pipeline.plains.storm_unet import BINS, HEADS, TILE, StormUNet, save_checkpoint


class TestUpperAir(unittest.TestCase):
    def test_uses_configured_ensemble_and_reports_weights(self) -> None:
        profiles = object()
        release = SimpleNamespace(air=Mock(), path=Path("pinned"))
        window, anchors = Mock(), Mock()
        detail = {}
        config = (Path("other"), {"version": "test-air", "kind": "air_v3"}, {})
        with (
            patch.object(publish, "configured", return_value=config) as lookup,
            patch.object(conditions, "AirEnsembleCompanion") as companion,
            patch.object(publish, "interpolate_profiles", return_value=[profiles]) as interp,
        ):
            blend = companion.return_value
            blend.models = [Mock()] * 4
            blend.channel_weights = np.array([0.7, 0.7, 0.4, 0.4, 0.4], np.float32)
            self.assertIs(publish.air_profiles(release, window, anchors, 100, detail), profiles)
            lookup.assert_called_once_with("air_v3", release.path, 100)
            companion.assert_called_once_with(*config)
            blend.predict.assert_called_once_with(window, anchors, release.air)
            interp.assert_called_once_with(window, blend.predict.return_value)
            self.assertEqual(detail["air_v2"]["members"], 4)
            self.assertEqual(detail["air_v2"]["kind"], "air_v3")
            self.assertEqual(detail["air_v2"]["channel_weights"][0], 0.7)

    def test_legacy_upper_air_fallback(self) -> None:
        release = SimpleNamespace(air=Mock(), path=Path("pinned"))
        config = (Path("legacy"), {"version": "earlier-air", "kind": "air_v2"}, {})
        detail = {}
        with (
            patch.object(publish, "configured", side_effect=[None, config]) as lookup,
            patch.object(conditions, "AirEnsembleCompanion") as companion,
            patch.object(publish, "interpolate_profiles", return_value=["profile"]),
        ):
            companion.return_value.models = [Mock()]
            companion.return_value.channel_weights = np.full(5, 0.5)
            self.assertEqual(publish.air_profiles(release, 1, 2, 3, detail), "profile")
            self.assertEqual(lookup.call_args_list, [
                call("air_v3", release.path, 3), call("air_v2", release.path, 3)
            ])
            companion.assert_called_once_with(*config)
            self.assertEqual(detail["air_v2"]["kind"], "air_v2")

    def test_base_air_without_companion(self) -> None:
        release = SimpleNamespace(air=Mock(), path=Path("base"))
        detail = {}
        with patch.object(publish, "configured", return_value=None), patch.object(
            publish, "interpolate_profiles", return_value=["base"]
        ):
            self.assertEqual(publish.air_profiles(release, 1, 2, 3, detail), "base")
            release.air.predict.assert_called_once_with(1, 2)
            self.assertEqual(detail, {})


class TestFastSnow(unittest.TestCase):
    def test_archived_numpy_matches_torch_and_bounds(self) -> None:
        rng = np.random.default_rng(812)
        x = rng.normal(size=(203, 76)).astype(np.float32)
        x[:, 0] = np.linspace(0, 120, len(x))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snow_student.npz"
            model = SnowStudentMLP(76)
            arrays = _export_npz(model, path)
            with torch.inference_mode():
                expected = model(torch.from_numpy(x)).numpy()
                # Apply the same physical bound used when verifying the torch export.
                expected[:, 1] = np.minimum(expected[:, 1], expected[:, 0])
            pred = predict_numpy(arrays, x, chunk=17)
            np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=1e-5)
            self.assertTrue(np.all((pred >= 0) & (pred <= [60, 1])))
            self.assertTrue(np.all(pred[:, 1] <= pred[:, 0]))
            arrays["scale"][3] = 0
            np.savez(path, **arrays)
            meta = dict(version=1, student="snow_fast_silu_mlp", inventory="catalog", ground=2,
                        sites="stations", in_dim=76, h1=96, h2=64)
            path.with_name("metadata.json").write_text(json.dumps(meta))
            with patch("pipeline.plains.ground.inventory", return_value=(None, None, "stations")), patch(
                "pipeline.plains.training.site_signature", return_value="catalog"
            ):
                with self.assertRaisesRegex(ValueError, "parameters"):
                    SnowFast(Path(tmp))

    def test_only_with_observations_and_fallback(self) -> None:
        base, fast = Mock(), Mock()
        base.info = {"products": ["snow_depth", "snow_depth_ge1"]}
        release = SimpleNamespace(snow=base, precip=None, ground=None, phase=None, gusts=None,
                                  residual=None, water=None)
        core = np.zeros((2, 18), np.float32)
        upper = np.zeros((2, 8, 5), np.float32)
        for active in (None, fast):
            engine = conditions.Conditions(release, np.zeros((2, 2)), np.arange(2), np.zeros(2), snow_fast=active)
            engine.start(0, np.zeros(2), None)
            self.assertEqual(engine.apply(0, core, upper)[1], {})
            predictor = active or base
            predictor.predict.return_value = np.array([[0.3, 0.2], [2, 0.5]], np.float32)
            with patch.object(conditions.snowpack, "Layout"), patch.object(conditions.snowpack, "PathFeatures"), patch.object(
                conditions.snowpack, "weather"
            ):
                engine.start(0, np.zeros(2), np.array([1]))
                _, maps = engine.apply(0, core, upper)
                np.testing.assert_allclose(maps["snow_depth"], [0.3, 2])
                np.testing.assert_allclose(maps["snow_depth_ge1"], [20, 50])
                self.assertEqual(set(maps), set(base.info["products"]))
        base.predict.assert_called_once()
        fast.predict.assert_called_once()

    def test_no_future_or_unverified_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            folder = parent / "fart-snow"
            folder.mkdir()
            (parent / "manifest.json").write_text('{"files":{"snow.pt":"ref"}}')
            (folder / "snow_student.npz").write_bytes(b"x")
            (folder / "metadata.json").write_text("{}")
            (folder / "verification.json").write_text('{"approved":true,"last_valid":99,"by_band":{},"checks":{}}')
            info = dict(version=folder.name, parent=companions.digest(parent / "manifest.json"), kind="snow_fast",
                        files={f.name: companions.digest(f) for f in folder.iterdir()})
            (folder / "manifest.json").write_text(json.dumps(info))
            key = companions.digest(folder / "manifest.json")
            with self.assertRaisesRegex(ValueError, "ineligible"):
                companions.check(folder, "snow_fast", parent, key, 99)
            with self.assertRaisesRegex(ValueError, "Mismatched fast snow"):
                companions.check(folder, "snow_fast", parent, key, 100)


class TestRadarLoss(unittest.TestCase):
    def test_floor_includes_only_cells_crossing_lower_thresholds(self) -> None:
        truth = np.arange(0, 60, 5, dtype=np.float32).repeat(20)
        probs = np.linspace(0.1, 0.8, len(truth), dtype=np.float32)[:, None]
        probs = probs * np.linspace(1.0, 0.5, BINS - 1, dtype=np.float32)
        cuts = nested_cuts(probs, truth, 1.0)
        reached = np.logical_and.accumulate(probs >= cuts, axis=1)
        for j in range(BINS - 1):
            self.assertEqual(reached[:, j].sum(), (truth >= (j + 1) * 5).sum())
        with self.assertRaisesRegex(ValueError, "verification"):
            select([{"day": 20260101}], Mock())

    def test_early_fields_fixed_and_scored_probabilities_actually_blended(self) -> None:
        item = dict(lead=1, f_r12=np.zeros((5, HEADS)), init=np.ones((5, HEADS)),
                    p_r12=np.full((5, HEADS, BINS - 1), 0.1),
                    p_unet=np.full((5, HEADS, BINS - 1), 0.7))
        field, prob = combine(item, {}, Mock())
        self.assertIs(field, item["f_r12"])
        self.assertIs(prob, item["p_r12"])
        item["lead"] = 6
        item["init"][0, 0] = np.nan
        p = dict(weight=0.25, tracked=False, cuts=np.full((HEADS, BINS - 1), 0.2))
        field, prob = combine(item, p, Mock())
        np.testing.assert_allclose(prob, 0.25)
        self.assertTrue(np.isnan(field[0, 0]))
        self.assertTrue(np.isfinite(field[1:]).all())

    def test_dry_and_missing_cells(self) -> None:
        x = torch.zeros((2, HEADS, BINS, 20, 20), requires_grad=True)
        y = torch.zeros((2, HEADS, 20, 20))
        valid = torch.ones_like(y, dtype=torch.bool)
        valid[:, :, :10] = False
        y[:, :, :10] = float("nan")
        loss = spatial_loss(x, y, valid, 0.25)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertFalse(x.grad[:, :, :, :10].any())
        self.assertTrue(x.grad[:, 0, :, 10:].any())
        self.assertEqual(spatial_loss(x, y, valid & False, 0.5).item(), 0)


class TestStormCalibration(unittest.TestCase):
    def test_thresholds_survive_published_grid_quantization(self) -> None:
        z = np.arange(-3200, 7501, dtype=np.float32) / 100
        sample = np.stack((z, z, z), axis=1)
        sample[12, 0] = np.nan
        original = sample.copy()
        for lo, hi in ((10, 45), (20, 35), (26.42, 29.32)):
            adjusted = storm_calibration_v4.remap(sample, (lo, hi))
            self.assertTrue(np.array_equal(sample, original, equal_nan=True))
            self.assertTrue(np.array_equal(np.isfinite(adjusted), np.isfinite(sample)))
            self.assertTrue(np.array_equal(adjusted[:, 0] >= 20, sample[:, 0] >= lo))
            self.assertTrue(np.array_equal(adjusted[:, 0] >= 35, sample[:, 0] >= hi))
            self.assertTrue(np.all(np.diff(adjusted[13:, 0]) >= 0))
            self.assertTrue(np.all(adjusted[13:, 1] <= adjusted[13:, 0]))
            self.assertTrue(np.array_equal(adjusted[:, 2], sample[:, 2]))

    def test_area_holdout_and_early_hours(self) -> None:
        field = np.linspace(5, 55, 500, dtype=np.float32)
        knots = storm_calibration_v4.thresholds(field, field)
        self.assertLess(knots[1.15][0], knots[0.85][0])
        self.assertLess(knots[1.15][1], knots[0.85][1])
        with self.assertRaises(ValueError):
            storm_calibration_v4.select([{"day": 20260101}], Mock())
        early = {"lead": 2, "f_r12": field, "p_r12": field}
        pred, probs = storm_calibration_v4.predict(early, {}, Mock())
        self.assertIs(pred, field)
        self.assertIs(probs, field)


class TestOfflineStorm(unittest.TestCase):
    def test_audit_is_bound_to_the_selected_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selection.json"
            path.write_text('{"frozen":1}')
            path.with_name("verification.json").write_text(json.dumps({
                "selection_sha256": storm_shadow.digest(path), "passes_tile_checks": False,
            }))
            self.assertEqual(storm_shadow.selection(path), {"frozen": 1})
            path.write_text('{"frozen":2}')
            with self.assertRaisesRegex(ValueError, "changed after audit"):
                storm_shadow.selection(path)

    def test_published_precision_and_exact_baseline(self) -> None:
        launch = dict(use=np.array([0, 2]), confidence=np.ones((2, 3), np.float32),
                      selected=np.array([2, 1, 0]))
        sky = np.array([[-32, -32, -32], [20.126, 17.6159, 15], [18, 10, 7]], np.float32)
        radar = np.array([[38, 26, 25], [np.nan, np.nan, np.nan]], np.float32)
        field = storm_shadow.continental(launch, dict(sky=sky, contrast=np.zeros(3)), radar, 5)
        self.assertAlmostEqual(field["reflectivity"][1], 20.13, places=4)
        self.assertAlmostEqual(field["refl_1km"][1], 17.62, places=4)
        self.assertEqual(field["reflectivity"][0], 18)
        self.assertTrue((field["reflectivity"] >= field["refl_1km"]).all())
        copy = {k: v.copy() for k, v in field.items()}
        storm_shadow.verify_baseline(field, copy)
        copy["refl_1km"][2] += 0.01
        with self.assertRaisesRegex(ValueError, "refl_1km at 1 cells"):
            storm_shadow.verify_baseline(field, copy)
        copy["refl_1km"] = copy["refl_1km"][:1]
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            storm_shadow.verify_baseline(field, copy)

    def test_two_real_networks_cover_overlapping_tiles(self) -> None:
        # Exercise both ends of the grid, missing imagery and a tile boundary.
        shape = (TILE, TILE + 7)
        y, x = np.indices(shape, dtype=np.float32)
        sites = np.column_stack((np.linspace(-100, -96, 8), np.full(8, 38), np.zeros(8)))
        a = dict(
            hour=499100, lon=-100 + x / 40, lat=38 + y / 40, sites=sites,
            rows=np.array([0, 69, TILE - 1]), cols=np.array([0, 67, TILE + 6]),
            prev=np.full(shape, -32, np.float32), initial=np.full((*shape, 3), -32, np.float32),
            flow=np.zeros((*shape, 2), np.float32), abi=np.full((4, *shape), np.nan, np.float32),
        )
        env = np.zeros((len(sites), WEATHER_CHANNELS), np.float32)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(402)
            pins = []
            for i in (1, 2):
                path = Path(tmp) / f"network-{i}.pt"
                save_checkpoint(StormUNet(base_width=4), path, {})
                pins.append(storm_shadow.digest(path))
            spatial = storm_shadow.Spatial(a, "cpu", Path(tmp), pins)
            p, count = spatial.infer(7, env, a["initial"])
            self.assertEqual(count, 2)
            self.assertEqual(p.shape, (3, HEADS, BINS - 1))
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            self.assertTrue(np.all(np.diff(p, axis=-1) <= 0))
            spatial.valid.fill(False)
            with self.assertRaisesRegex(ValueError, "Uncovered"):
                spatial.infer(7, env, a["initial"])
            with self.assertRaisesRegex(ValueError, "Unexpected research network"):
                storm_shadow.Spatial(a, "cpu", Path(tmp), pins[::-1])


if __name__ == "__main__":
    unittest.main()
