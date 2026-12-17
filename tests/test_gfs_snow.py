"""Regression checks for GFS precipitation phase, cadence and snowfall windows."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import gfs_snow
from pipeline.config import COLOR_SCALES
from pipeline.models import gfs
from pipeline.processor import FieldProcessor
from pipeline.unified_scheduler import MODEL_MAP, _RunState, _build_render_item


class GfsSnowTests(unittest.TestCase):
    def test_download_and_display_contract(self):
        patterns = gfs.PARAM_SEARCH_STRINGS
        self.assertIn(":PRES:surface:", patterns.values())
        for level in gfs.SNOW_LEVELS:
            self.assertIn(f":TMP:{level} mb:", patterns.values())
        self.assertRegex(":CSNOW:surface:120-123 hour ave fcst:", patterns["snow_bucket"])
        self.assertNotRegex(":CSNOW:surface:123 hour fcst:", patterns["snow_bucket"])
        self.assertTrue(gfs_snow.PRODUCTS.keys() <= set(MODEL_MAP["gfs"].rendered_params))
        for name, period in gfs_snow.FIXED.items():
            scale = COLOR_SCALES[name]
            self.assertEqual(scale["unit"], "in")
            for key in ("bounds", "colors", "tick_vals"):
                self.assertEqual(scale[key], COLOR_SCALES[f"kuchera_{period}hr"][key])

    def test_phase_transition_ice_and_intermittent_precipitation(self):
        def endpoint(flags):
            return {name: np.array([float(v == name) for v in flags]) for name in gfs_snow.FLAGS}
        prev = endpoint(["csnow", "crain", "cicep", "cfrzr", None, None, "csnow", "csnow"])
        curr = endpoint(["csnow", "csnow", "cicep", "cfrzr", None, "crain", None, None])
        curr["tp"] = np.array([4.0]*6 + [1.9, np.nan])
        curr["bucket_snow"] = np.ones(8)
        prev["tp"] = np.full(8, 2.0)
        np.testing.assert_allclose(gfs_snow.snow_water(prev, curr), [2, 1, 0, 0, 2, 0, 0, np.nan])
        del prev["tp"]
        np.testing.assert_allclose(gfs_snow.snow_water(prev, curr), [4, 2, 0, 0, 4, 0, 1.9, np.nan])

    def test_scheduler_waits_for_missing_input_and_includes_f000(self):
        model = MODEL_MAP["gfs"]
        run = datetime(2026, 12, 16)
        state = _RunState(model, run, "2026121600", [123], set(), set(), {}, {}, [], [])
        paths = {h: Path(str(h)) for h in range(111, 121)}
        paths[123] = Path("123")
        self.assertEqual(state.renderable(set(), paths), [123])
        del paths[119]
        self.assertEqual(state.renderable(set(), paths), [])
        paths = {h: Path(str(h)) for h in range(7)}
        self.assertEqual(_build_render_item(model, run, 6, paths)["lookback_strs"]["0"], "0")

    def test_only_complete_windows_across_cadence_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "20261216"
            base.mkdir()
            def source(h):
                return base / f"subset_abcd__gfs.t00z.pgrb2.0p25.f{h:03d}"
            def totals(h):
                return gfs_snow.totals(source(h), h, {}, list(gfs_snow.PRODUCTS))
            for h in gfs_snow.HOURS[1:]:
                duration = 1 if h <= 120 else 3
                np.savez(gfs_snow.increment_path(base, "2026121600", h),
                         fixed=np.array([duration]), variable=np.array([duration * 2]))
            self.assertFalse(totals(5))
            self.assertEqual(set(totals(6)), {"kuchera_6hr", "snow_10to1_6hr"})
            for h in (12, 119, 120, 123, 126, 129, 132, 384):
                for key, length in gfs_snow.PRODUCTS.items():
                    self.assertEqual(totals(h)[key][0], length * (1 if key in gfs_snow.FIXED else 2))
            gfs_snow.increment_path(base, "2026121600", 115).unlink()
            self.assertEqual(set(totals(123)), {"kuchera_6hr", "snow_10to1_6hr"})
            self.assertEqual(set(totals(126)), {"kuchera_6hr", "snow_10to1_6hr"})
            self.assertEqual(set(totals(129)), set(gfs_snow.PRODUCTS))
            with patch.object(FieldProcessor, "extract_all_params", return_value={}), \
                 patch.object(FieldProcessor, "_compute_snow_products") as all_snow:
                FieldProcessor().process_for_render(source(12), list(gfs_snow.PRODUCTS), 12, None, {})
                all_snow.assert_not_called()
