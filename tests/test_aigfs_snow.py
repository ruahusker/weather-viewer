"""Experimental AIGFS phase screening, forecast windows and point values."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import aigfs_snow as snow
from pipeline.models import aigfs, global_feeds
from pipeline.unified_scheduler import MODEL_MAP, _build_render_item, _RunState
from web.app import _point_label


class AigfsSnowTests(unittest.TestCase):
    def test_profile_ignores_underground_levels(self) -> None:
        screen = np.array([268., 268.])
        fields = {}
        for p in aigfs.SNOW_LEVELS:
            fields["gh", p] = np.full(2, 100 if p == 1000 else 1500)
            fields["t", p] = np.full(2, 278 if p == 1000 else 270)
        warm = snow.warmest_temperature(screen, np.array([0., 800.]), fields)
        np.testing.assert_array_equal(warm, [278., 270.])
        np.testing.assert_array_equal(screen, [268., 268.])

    def test_screen_both_endpoints_before_either_ratio(self) -> None:
        start = np.array([270., 274., 268., 273.15, 260.])
        end = np.array([269.16, 265., 274., 273.15, 264.])
        fixed, variable = snow.estimates(np.array([25.4, 25.4, 25.4, 25.4, -1]), start, end)
        np.testing.assert_allclose(fixed, [10, 0, 0, 10, 0])
        np.testing.assert_allclose(variable, [14, 0, 0, 8.02, 0])

    def test_hours_and_required_inputs(self) -> None:
        model = MODEL_MAP["aigfs"]
        self.assertTrue(model.snow_products)
        self.assertTrue(snow.PRODUCTS.keys() <= set(model.rendered_params))
        for level in (500, 600, 700, 850, 925, 1000):
            for key in ("temp", "gh"):
                self.assertIn(f"{key}_{level}mb", model.param_search)
        dt = datetime(2026, 12, 17, 6)
        for end, prior in [(6, [0]), (12, [0, 6]), (384, [372, 378])]:
            paths = {h: Path(str(h)) for h in [*prior, end]}
            state = _RunState(model, dt, "2026121706", [end], set(), set(), {}, {}, [], [])
            self.assertEqual(state.renderable(set(), paths), [end])
            item = _build_render_item(model, dt, end, paths)
            self.assertEqual(list(item["lookback_strs"]), list(map(str, prior)))
            del paths[prior[0]]
            self.assertFalse(state.renderable(set(), paths))

    def test_full_windows_and_cache(self) -> None:
        with TemporaryDirectory() as tmp:
            paths = {h: global_feeds.cache_path(Path(tmp), "aigfs", "2026121706", h)
                     for h in (0, 6, 12)}
            paths[0].parent.mkdir(parents=True)
            def profile(path, run, hour, terrain, grid):
                return np.array([269.16 if hour == 6 else 271.16]), np.array([25.4])
            requested = list(snow.PRODUCTS)
            with patch.object(snow, "_terrain", return_value=(np.zeros(1), "grid")), \
                    patch.object(snow, "_profile", side_effect=profile):
                self.assertEqual(snow.totals(paths[0], 0, {}, requested), {})
                totals = snow.totals(paths[12], 12, paths, requested)
                np.testing.assert_allclose(totals["kuchera_12hr"], 26)
                np.testing.assert_allclose(totals["kuchera_6hr"], 12)
                np.testing.assert_allclose(totals["snow_10to1_12hr"], 20)
                np.testing.assert_allclose(totals["snow_10to1_6hr"], 10)
            first = snow.totals(paths[6], 6, paths, requested)
            self.assertEqual(set(first), {"kuchera_6hr", "snow_10to1_6hr"})
            self.assertEqual(set(snow.totals(paths[12], 12, {6: paths[6]}, requested)), set(first))
            wrong = global_feeds.cache_path(Path(tmp), "aigfs", "2026121700", 6)
            self.assertFalse(snow.totals(paths[12], 12, {6: wrong}, requested))

    def test_experimental_point_label_is_scoped(self) -> None:
        for key in snow.PRODUCTS:
            self.assertIn("Experimental", _point_label("aigfs", key, "Snow (in)"))
            self.assertEqual(_point_label("aifs", key, "Snow (in)"), "Snow (in)")
        self.assertEqual(_point_label("aigfs", "precip_6h", "Precip"), "Precip")
