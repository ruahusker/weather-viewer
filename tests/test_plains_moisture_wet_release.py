"""Protection against incompatible gauge, predictor and FART map releases."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pipeline.plains import conditions, grids, products, wet_day, wet_release
from scripts.fart_moisture import wet_package


class WetRelease(unittest.TestCase):
    def test_nesting_requires_two_complete_gauge_checks(self) -> None:
        for source in wet_release.GAUGES:
            path = wet_package.DOCS / f"fart-wet-{source}-20261227.json"

            def read(path: Path = path) -> dict:
                return json.loads(path.read_bytes())

            wet_release.verify_gauges(read(), source)
            for field, changes in [
                (("all", "map", "brier"), 0.9),
                (("F42", "map", "brier"), 0.9),
                (("F60", "size"), 0),
                (("all", "frozen", "brier"), 0.0),
                (("all", "fixed", "comparison", "paired_interval"), [-0.01, 0.00001]),
                (("all", "fixed", "comparison", "blocks"), 2),
                (("all", "fixed", "comparison", "selected"), float("nan")),
                (("worst",), [0, 1.01e-6, 0]),
                (("count",), 11),
            ]:
                data = read()
                cursor = data
                for key in field[:-1]:
                    cursor = cursor[key]
                cursor[field[-1]] = changes
                with self.assertRaises(ValueError, msg=str(field)):
                    wet_release.verify_gauges(data, source)

    def test_verified_model_and_method_only(self) -> None:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = wet_release.verification()
            hashes = dict(report["files"])
            for source in wet_release.GAUGES:
                path = wet_package.DOCS / f"fart-wet-{source}-20261227.json"
                (folder / (source + ".json")).write_bytes(path.read_bytes())
                self.assertEqual(hashes[source + ".json"], wet_release.digest(path))
            wet_release.validate(folder, report, wet_release.BASE, hashes)
            for r, p, h in [
                (report, "bad", hashes),
                ({**report, "approved": False}, wet_release.BASE, hashes),
                ({**report, "last_valid": 1}, wet_release.BASE, hashes),
                (report, wet_release.BASE, {**hashes, "fit.json": "wrong"}),
                (report, wet_release.BASE, {"fit.json": wet_day.DECISION}),
            ]:
                with self.assertRaises(ValueError):
                    wet_release.validate(folder, r, p, h)

    def test_release_dependencies(self) -> None:
        names = list(wet_release.INPUTS)
        manifest = {
            "version": "fart-conus-v2a",
            "daily": ["liquid_ge05", "liquid_ge1"],
            "precip": ["rain_ge010", "rain_ge050"],
        }
        cfgs = [(Path(name), {"version": name}, {}) for name in names]
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                wet_release,
                "digest",
                side_effect=lambda path: wet_release.INPUTS[path.parent.name],
            ),
        ):
            folder = Path(tmp)
            (folder / "fit.json").write_bytes(
                (wet_package.DOCS / "fart-water-lock-20261227.json").read_bytes()
            )
            ok = wet_release.open_history(folder, folder, manifest, *cfgs)
            self.assertEqual(ok.next_hour, 1)
            for i in range(4):
                missing = cfgs.copy()
                missing[i] = None
                with self.assertRaises(ValueError):
                    wet_release.open_history(folder, folder, manifest, *missing)
            with self.assertRaises(ValueError):
                wet_release.open_history(
                    folder, folder, {**manifest, "daily": ["liquid_ge05"]}, *cfgs
                )

    def test_optional_map_does_not_extend_daily_network(self) -> None:
        key = wet_day.PRODUCT
        self.assertIn(key, products.PARAMETERS)
        self.assertEqual(key, products.WET_DAY)
        self.assertNotIn(key, products.DAILY)
        self.assertEqual(len(products.DAILY), 5)
        self.assertEqual(products.first_hour(key), 24)
        self.assertEqual(products.last_hour(key, 84), 60)
        self.assertEqual(products.last_hour(key, 48), 48)
        from pipeline.config import COLOR_SCALES

        scales = COLOR_SCALES.copy()
        products.register_scales(scales)
        self.assertEqual(scales[key]["unit"], "%")
        self.assertEqual(scales[key]["colors"], scales["liquid_ge05"]["colors"])
        sample = np.array([0, 12.34, 60.59, 100], dtype="f")
        np.testing.assert_array_equal(
            grids.unpack(key, grids.pack(key, sample)), sample
        )

    def test_only_exact_hour_uses_final_probability(self) -> None:
        c = conditions.Conditions(None, None, None, None, block_size=2)
        self.assertFalse(c.wet_day_enabled)
        values = np.zeros((5, 18), "f")
        values[:, 10] = [0, 0.1, 0.65, 0.5, 1]
        values[:, 11] = 0.3
        c.predicted = np.ones((5, 8), "f") * 0.3
        c.wet_distribution = np.zeros((5, 3), "f")
        c.wet_lead = 6
        with self.assertRaises(ValueError):
            c.wet_input(7, values)
        original = values.copy()
        got = c.wet_input(6, values)
        self.assertEqual(got[0], 0)
        self.assertTrue(np.all(got[1:] > 0))
        np.testing.assert_array_equal(values, original)
        with self.assertRaises(ValueError):
            c.wet_input(6, values)
