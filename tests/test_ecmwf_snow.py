"""ECMWF extended lead times and rolling snowfall from cumulative GRIB fields."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

import eccodes
import numpy as np

from pipeline import ecmwf_snow
from pipeline.models import ecmwf
from pipeline.unified_scheduler import MODEL_MAP, _RunState, _build_render_item, _canonical_forecast_hours
from web import model_points


class EcmwfSnowTests(unittest.TestCase):
    def test_schedule_and_inputs(self) -> None:
        model = MODEL_MAP["ecmwf"]
        for run in (0, 12):
            self.assertEqual(list(model.get_fxx(run)), [*range(0, 145, 3), *range(150, 361, 6)])
        for run in (6, 18):
            self.assertFalse(model.get_fxx(run))
        old = {"forecast_hours": list(range(0, 145, 3)), "is_complete": True}
        self.assertEqual(_canonical_forecast_hours(model, "2026121600", old)[-1], 144)
        self.assertTrue(model.snow_products)
        self.assertTrue(ecmwf_snow.PRODUCTS.keys() <= set(model.rendered_params))
        for field in (":sf:sfc:", ":sp:sfc:", ":2t:sfc:", *(f":t:{p}:pl:" for p in (1000, 925, 850, 700, 600, 500))):
            self.assertIn(field, model.param_search.values())

    def test_scheduler_includes_left_endpoint_and_waits_for_history(self) -> None:
        model = MODEL_MAP["ecmwf"]
        run = datetime(2026, 12, 16, 12)
        for hour, earlier in ((6, [0, 3]), (150, [138, 141, 144]), (360, [348, 354])):
            paths = {h: Path(str(h)) for h in [*earlier, hour]}
            state = _RunState(model, run, "2026121612", [hour], set(), set(), {}, {}, [], [])
            self.assertEqual(state.renderable(set(), paths), [hour])
            item = _build_render_item(model, run, hour, paths)
            self.assertEqual(list(item["lookback_strs"]), list(map(str, earlier)))
            del paths[earlier[0]]
            self.assertFalse(state.renderable(set(), paths))

    @staticmethod
    def write_step(directory: Path, hour: int, water_m: float, warm_k: float) -> Path:
        """Make small IFS-like records, including a warm subterranean level."""
        path = directory / f"subset_test__20261216120000-{hour}h-oper-fc.grib2"
        fields = [("sf", 0, water_m), ("sp", 0, 95000), ("2t", 0, 260)]
        for p in ecmwf.SNOW_LEVELS:
            fields.append(("t", p, {1000: 290, 925: warm_k}.get(p, 255)))
        with path.open("wb") as stream:
            for name, level, value in fields:
                gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                try:
                    def set_key(key: str, val: str | int) -> None:
                        eccodes.codes_set(gid, key, val)

                    set_key("dataDate", 20261216)
                    set_key("dataTime", 1200)
                    if name == "sf":
                        set_key("stepType", "accum")
                    if name == "t":
                        set_key("typeOfLevel", "isobaricInhPa")
                        set_key("level", level)
                    set_key("shortName", name)
                    set_key("endStep", hour)
                    eccodes.codes_set_values(gid, np.full(eccodes.codes_get(gid, "numberOfPoints"), value, dtype=float))
                    eccodes.codes_write(gid, stream)
                finally:
                    eccodes.codes_release(gid)
        return path

    def test_intervals_use_their_own_ratio_and_point_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {h: self.write_step(Path(tmp), h, water, warm) for h, water, warm in (
                (138, .0254, 270), (141, .0508, 269.16), (144, .0762, 271.16), (150, .1016, 273.16))}
            keys = list(ecmwf_snow.PRODUCTS)
            # The last 6 h give 8 inches. F141 and F144 add 14 and 12 inches.
            fields = ecmwf_snow.totals(paths[150], 150, paths, keys)
            np.testing.assert_allclose(fields["kuchera_6hr"], 8, atol=.001)
            np.testing.assert_allclose(fields["kuchera_12hr"], 34, atol=.001)
            np.testing.assert_allclose(fields["snow_10to1_6hr"], 10, atol=.001)
            np.testing.assert_allclose(fields["snow_10to1_12hr"], 30, atol=.001)
            point = model_points.sample("ecmwf", 150, "kuchera_12hr", 40, 10, paths.get)
            self.assertEqual(point["period_hours"], 12)
            self.assertAlmostEqual(point["value"], 34, places=2)
            fixed = model_points.sample("ecmwf", 150, "snow_10to1_6hr", 40, 10, paths.get)
            self.assertEqual(fixed["period_hours"], 6)
            self.assertAlmostEqual(fixed["value"], 10, places=2)

    def test_incomplete_windows_and_missing_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {h: self.write_step(Path(tmp), h, water, 271.16)
                     for h, water in ((0, 0), (3, .0254), (6, .0253), (12, .0508))}
            keys = list(ecmwf_snow.PRODUCTS)
            self.assertFalse(ecmwf_snow.totals(paths[3], 3, paths, keys))
            fields = ecmwf_snow.totals(paths[6], 6, paths, keys)
            self.assertEqual(set(fields), {"kuchera_6hr", "snow_10to1_6hr"})
            np.testing.assert_allclose(fields["kuchera_6hr"], 12, atol=.001)
            # Missing F009 prevents a profile sum. Fixed ratios only need endpoints.
            fields = ecmwf_snow.totals(paths[12], 12, paths, keys)
            self.assertEqual(set(fields), set(ecmwf_snow.FIXED))
            np.testing.assert_allclose(fields["snow_10to1_12hr"], 20, atol=.001)
            self.assertFalse(ecmwf_snow.totals(paths[12], 12, {}, keys))
