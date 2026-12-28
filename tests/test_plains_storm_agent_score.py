"""Scoring, timestamps, map units and outcome isolation for the Northeast drive."""

from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_agent import atlas, bundle, contrast, evaluate, replay
from scripts.fart_agent import files as f


class OutcomeIsolation(unittest.TestCase):
    def test_sorted_receipt_does_not_swap_forecasts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = f.arrays(root / "reference.npz", {"x": np.array([10.0])})
            seal = "a" * 64
            control = f.record(
                root / "reference.json",
                {
                    "seal": seal,
                    "release": evaluate.SNAP,
                    "reference": key,
                    "capture": (evaluate.START + timedelta(minutes=34)).isoformat(),
                },
            )
            saved = {
                "agent": {"x": np.array([30.0])},
                "physics": {"x": np.array([20.0])},
            }
            with patch.object(evaluate, "sealed", return_value=({}, saved)):
                fields = evaluate.forecasts(root, seal, control)
            self.assertEqual(tuple(fields), evaluate.NAMES)
            self.assertEqual([row["x"][0] for row in fields.values()], [10, 20, 30])

    def test_no_control_before_forecast(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(evaluate.grids, "Reader", side_effect=AssertionError):
                with self.assertRaises(FileNotFoundError):
                    evaluate.reference(root, "0" * 64, root)
                with self.assertRaises(FileNotFoundError):
                    evaluate.forecasts(root, "0" * 64, "x" * 64)
                for hour in (0, 5):
                    with self.assertRaises(ValueError):
                        evaluate.observed(root, evaluate.START + timedelta(hours=hour))
            for alt in (f.DRESS, "2026122818"):
                f.record(root / f"sealed-{alt}.json", {"issue": alt})
                with self.assertRaises(FileNotFoundError):
                    evaluate.sealed(root, "x" * 64)

    def test_geographic_bounds(self) -> None:
        self.assertEqual(f.CORE, np.s_[144:336, 144:336])
        self.assertEqual(f.window(f.N), np.s_[272:464, 1456:1648])
        np.testing.assert_array_equal(f.HOURS, [1, 2, 3, 4])

    def test_reference_units(self) -> None:
        np.testing.assert_allclose(
            evaluate.convert("temp_2m", np.array([32.0, 50.0])), [0, 10]
        )
        np.testing.assert_allclose(
            evaluate.convert("dewpoint_2m", np.array([14.0])), [-10]
        )
        np.testing.assert_allclose(evaluate.convert("precip", np.ones(1)), [25.4])
        with self.assertRaises(ValueError):
            evaluate.convert("reflectivity", np.array([np.nan]))

    def test_preserve_missing_measurements(self) -> None:
        a = np.array([1.0, np.nan, 4.0])
        x = np.array([4.0, 110.0, 3.0])
        d = evaluate.summary(a, x)
        self.assertEqual((d["n"], d["mae"], d["bias"]), (2, 2.0, 1.0))
        self.assertIsNone(evaluate.summary(a * np.nan, x)["mae"])
        with self.assertRaises(ValueError):
            evaluate.summary(x, a)
        y = np.zeros((40, 40))
        y[:2] = np.nan
        y[20, 20] = 20
        raw = np.nan_to_num(y, nan=35.0)
        card = evaluate.scores(evaluate.cells(y, raw, 20))
        self.assertEqual(card["measured"], 1520)
        self.assertEqual(card["hits"], 1)
        self.assertEqual(card["false"], 0)
        self.assertEqual(card["fss33"], 1.0)

    def test_sums_are_pooled_and_equal_support(self) -> None:
        a = np.zeros((4, 36, 33))
        a[0, 8, 8] = 20
        a[2, 20:24, 18:22] = 35
        y = [dict.fromkeys(evaluate.RADAR, row) for row in a]
        arms = {
            name: dict.fromkeys(evaluate.RADAR, a.copy()) for name in evaluate.NAMES
        }
        arms["physics"]["reflectivity"][0, 8, 8] = 0
        arms["agent"]["reflectivity"][3, 9, 9] = 25
        results = evaluate.radar_summary(arms, y)["reflectivity"]["20"]
        pooled = results["pooled"]
        self.assertEqual(pooled["physics"]["hits"], 16)
        self.assertEqual(pooled["agent"]["hits"], 17)
        self.assertEqual(pooled["r29a"]["csi"], 1.0)
        self.assertAlmostEqual(pooled["physics"]["csi"], 16 / 17)
        self.assertLess(pooled["agent-r29a"]["per1000"], 3.0)
        self.assertFalse(pooled["agent-r29a"]["within_limits"])
        self.assertIsNone(results["4"]["r29a"]["fss33"])
        self.assertIsNone(results["4"]["agent-r29a"]["far"])
        self.assertFalse(results["4"]["agent-r29a"]["within_limits"])
        with self.assertRaises(ValueError):
            evaluate.incremental(pooled["physics"], dict(pooled["agent"], observed=44))


class Replay(unittest.TestCase):
    def test_threshold_flips_and_units(self) -> None:
        earlier = {"reflectivity": np.array([[-32.0, 5, 20, 35]], dtype="f")}
        later = {"reflectivity": np.array([[5.0, 6, 19, 35]], dtype="f")}
        row = replay.delta(earlier, later)["reflectivity"]
        self.assertEqual(row["threshold_flips"], {"5": 1, "20": 1, "35": 0})
        self.assertEqual(row["changed"], 3)
        self.assertEqual(row["max_abs"], 37)
        self.assertEqual(replay.delta(earlier, earlier)["reflectivity"]["mean_abs"], 0)
        for bad in (
            {},
            {"reflectivity": np.array([1])},
            {"reflectivity": later["reflectivity"].astype("d")},
            {"reflectivity": later["reflectivity"] * np.nan},
        ):
            with self.assertRaises(ValueError):
                replay.delta(earlier, bad)


class Comparison(unittest.TestCase):
    def test_changes_and_missing(self) -> None:
        y = np.array([[20, 30, 0, 10, np.nan]], dtype="f")
        control = np.array([[0, 20, 0, 40, 20]])
        trial = np.array([[20, 5, 20, 5, 0]])
        self.assertEqual(
            contrast.changes(y, control, trial, 20),
            {
                "hits_added": 1,
                "hits_removed": 1,
                "false_added": 1,
                "false_removed": 1,
                "unmeasured_changes": 1,
            },
        )
        for d in (-32, 10):
            with self.assertRaises(ValueError):
                contrast.changes(y, control, trial, d)

    def test_less_coverage_and_ties(self) -> None:
        rng = np.random.default_rng(7701)
        y = rng.integers(0, 60, (36, 36)).astype("f")
        y[1:4, 6:10] = np.nan
        fields = rng.integers(0, 45, (2, *y.shape)).astype("f")
        fields[0, :5] = 0
        h = 1
        raw = {
            str(d): {
                str(h): {
                    n: evaluate.scores(evaluate.cells(y, z, d))
                    for n, z in zip(("physics", "agent"), fields, strict=True)
                }
            }
            for d in evaluate.THRESHOLDS
        }
        one = contrast.match(y, fields, raw, h)
        self.assertEqual(contrast.match(y, fields, raw, h), one)
        for d, q in one.items():
            expected = min(s["forecast"] for s in raw[d]["1"].values())
            self.assertEqual(
                [s["forecast"] for s in q["equal_area"].values()], [expected, expected]
            )
        raw["20"]["1"]["physics"]["hits"] += 1
        with self.assertRaises(ValueError):
            contrast.match(y, fields, raw, h)

    def test_fixed_support_does_not_hide_uncertain_origins(self) -> None:
        y = np.array([[20, 20, 0, 0, np.nan]])
        a = np.array([[20, 0, 20, 0, 20]])
        s = np.array([[[1, 0, 1, 1, 0]], [[1, 1, 0, 1, 0]]], dtype="f")
        result = contrast.support(y, np.stack([a, a]), s)
        self.assertEqual(result["both"]["agent"]["measured"], 2)
        self.assertEqual(result["both"]["agent"]["hits"], 1)
        self.assertEqual(result["one_or_both_weak"]["physics"]["false"], 1)
        self.assertEqual(result["one_or_both_weak"]["agent"]["measured"], 2)
        self.assertEqual(result["one_or_both_weak"]["agent"]["hits"], 0)
        with self.assertRaises(ValueError):
            contrast.support(y, np.stack([a, a]), s + 1.0)


class OfflineReview(unittest.TestCase):
    def test_archive_order_and_identity(self) -> None:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parts = {"b.txt": b"b", "a/img.png": b"arbitrary bytes"}
            first = bundle.save(folder / "a.zip", parts)
            self.assertEqual(
                first, bundle.save(folder / "b.zip", dict(reversed(parts.items())))
            )
            self.assertEqual(first, bundle.save(folder / "a.zip", parts))
            with self.assertRaises(ValueError):
                bundle.save(folder / "a.zip", dict(parts, extra=b"x"))
            for bad in ("../x", "a/../b", "/a", "a\\b"):
                with self.assertRaises(ValueError):
                    bundle.save(folder / "c.zip", {bad: b"bad name"})

    def test_guide_time_and_units(self) -> None:
        item = bundle.guide(f.ISSUE, "c" * 64)
        self.assertIn("18Z, 19Z, 20Z, 21Z", item)
        self.assertIn("EPSG 5070", item)
        self.assertIn("3000", item)
        self.assertIn("Rehearsal", bundle.guide(f.DRESS, "b" * 64))


class GraphicsTests(unittest.TestCase):
    def test_boundaries_are_inclusive(self) -> None:
        fields = np.array([np.nan, -32, 4.99, 5, 19.99, 20, 34.99, 35, 80])
        np.testing.assert_array_equal(
            atlas.indices("reflectivity", fields), [-1, 0, 0, 1, 3, 4, 6, 7, 15]
        )
        for name in atlas.PRODUCTS:
            bounds, colors, m, b, _ = atlas.palette(name)
            self.assertGreater(m, 0.0)
            self.assertTrue(np.isfinite(b))
            self.assertEqual(len(bounds), len(colors))
            self.assertTrue((np.diff(bounds) > 0).all())
        for dtype in (np.float32, np.float64):
            edge = dtype(25.4)
            mm = np.array([0, np.nextafter(edge, dtype(0)), edge], dtype=dtype)
            np.testing.assert_array_equal(atlas.indices("kuchera_mm", mm), [0, 3, 4])
            np.testing.assert_array_equal(atlas.indices("precip_mm", mm), [0, 8, 9])
        self.assertEqual(atlas.indices("temp_c", np.zeros(1))[0], 6)
        with self.assertRaises(ValueError):
            atlas.palette("invented")
        with self.assertRaises(ValueError):
            atlas.tile("reflectivity", np.ones((32, 32)))

    def test_shared_forecast_pixels(self) -> None:
        a = np.full((192, 192), 35.0)
        tile = atlas.tile("reflectivity", a)
        self.assertEqual(tile.size, (384, 384))
        self.assertEqual(tile.getpixel((1, 1)), (255, 255, 0))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tile.png"
            sig = atlas.save(tile, p)
            self.assertEqual(sig, f.hash_file(p))
            self.assertEqual(sig, atlas.save(tile, p))
            with self.assertRaises(ValueError):
                atlas.save(atlas.tile("reflectivity", a - 13), p)
