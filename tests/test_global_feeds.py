"""Global feeds, gridded point values and ensemble accumulation windows."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pipeline import ecmwf_snow
from pipeline.cleanup import _extract_grib_run_id
from pipeline.models import aifs, ecmwf, eps, global_feeds as feeds
from pipeline.unified_scheduler import MODEL_MAP, _canonical_forecast_hours, _build_render_item
from web import model_points


class GlobalFeedsTests(unittest.TestCase):
    def test_model_hours(self) -> None:
        for cycle in (0, 6, 12, 18):
            self.assertEqual(list(MODEL_MAP["aigfs"].get_fxx(cycle)), list(range(0, 385, 6)))
            self.assertEqual(list(MODEL_MAP["aifs"].get_fxx(cycle)), list(range(0, 361, 6)))
            self.assertEqual(MODEL_MAP["eps"].get_fxx(cycle), ecmwf.get_run_fxx(cycle))
            self.assertEqual(list(MODEL_MAP["gefs"].get_fxx(cycle)),
                             [*range(0, 241, 3), *range(246, 385, 6)])
        self.assertFalse(feeds.handles("gefs", 240))
        self.assertTrue(feeds.handles("gefs", 246))
        meta = {"is_complete": True, "forecast_hours": list(range(0, 241, 3))}
        self.assertEqual(_canonical_forecast_hours(MODEL_MAP["gefs"], "2026121612", meta)[-1], 240)
        meta["is_complete"] = False
        self.assertEqual(_canonical_forecast_hours(MODEL_MAP["gefs"], "2026121612", meta)[-1], 384)

    def test_feed_paths_and_retention(self) -> None:
        run = "2026121612"
        for model in feeds.CACHE_DIRS:
            path = feeds.cache_path(Path("/cache"), model, run, 360)
            self.assertEqual(_extract_grib_run_id(path), run)
        self.assertIn("/ifs/0p1/oper/", feeds._ec_path("ecmwf", run, 360, "pl"))
        self.assertIn("/aifs-single/0p25/oper/", feeds._ec_path("aifs", run, 360))
        self.assertIn("/ifs/0p25/enfo/", feeds._ec_path("eps", run, 360, "ef"))

    def test_aifs_snow_uses_six_hour_steps(self) -> None:
        self.assertEqual(aifs.snow_lookback(360), [348, 354])
        model = MODEL_MAP["aifs"]
        self.assertTrue(ecmwf_snow.PRODUCTS.keys() <= set(model.rendered_params))
        dt = datetime(2026, 12, 16, 18)
        paths = {h: Path(f"f{h}") for h in (348, 354, 360)}
        item = _build_render_item(model, dt, 360, paths)
        self.assertEqual(set(item["lookback_strs"]), {"348", "354"})

    def test_eps_snow_uses_member_differences(self) -> None:
        start = np.full((50, 2, 1), 0.1)
        end = start.copy()
        end[:5] += 0.0254
        end[5:20] += 0.005
        end[-1, 1] = np.nan
        products = eps.snow_probabilities(end, start)
        for threshold, probability in ((1, 40), (3, 10), (6, 10), (12, 0), (18, 0)):
            grid = products[f"eps_snow_24h_{threshold}in"]
            self.assertAlmostEqual(grid[0, 0], probability, places=4)
            self.assertTrue(np.isnan(grid[1, 0]))

    def test_eps_duplicate_member_rejected(self) -> None:
        rows = [dict(type="pf", param="sf", levtype="sfc", step="24", number=str(n))
                for n in [*range(1, 50), 49]]
        with patch.object(eps, "index", return_value=rows):
            with self.assertRaisesRegex(ValueError, "Incomplete EPS"):
                eps._members(None, "root", "2026121612", 24, "sf")

    def test_native_eps_probability_at_point(self) -> None:
        with TemporaryDirectory() as tmp:
            path = feeds.cache_path(Path(tmp), "eps", "2026121612", 360)
            path.parent.mkdir(parents=True)
            key = "eps_snow_24h_3in"
            grid = np.full((eps.LAT.size, eps.LON.size), 28, dtype=np.float32)
            np.savez(path, **{key: grid})
            point = model_points.sample("eps", 360, key, 41.14, -96.17, lambda h: path)
            self.assertEqual(point["period_hours"], 24)
            self.assertEqual(point["value"], 28)
            self.assertEqual((point["grid_lat"], point["grid_lon"]), (41.25, -96.25))
            self.assertFalse(eps.decode(path, ["temp_2m"], 360))
