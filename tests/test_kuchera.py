"""Test the profile method, accumulation windows, and Blend snow guidance."""
from datetime import datetime
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from pipeline import kuchera
from pipeline.models import hrrr, nbm, rrfs
from web.app import app


class KucheraTests(unittest.TestCase):
    def test_nws_branches_and_nonnegative_output(self):
        np.testing.assert_allclose(
            kuchera.snow_ratio(np.array([251.16, 269.16, 271.16, 273.16, 280])),
            [32, 14, 12, 8, 0], atol=1e-6)

    def test_warm_nose_excludes_underground_and_respects_missing_data(self):
        result = kuchera.hourly_snow(
            np.full(5, 269.16), np.array([100000, 80000, 96000, 98000, 95000]),
            np.array([25.4, 25.4, 0, 25.4, np.nan]),
            [(875, np.array([273.16, 284, np.nan, np.nan, 269.16])),
             (500, np.full(5, 240.0))])
        np.testing.assert_allclose(result, [8, 14, 0, np.nan, np.nan])

    def test_profile_inputs_on_both_models(self):
        for search in (hrrr.PRS_SEARCH_STRINGS, rrfs.PARAM_SEARCH_STRINGS):
            for level in range(500, 1001, 25):
                self.assertIn(f":TMP:{level} mb:", search.values())
        for search, water in ((hrrr.PARAM_SEARCH_STRINGS, "WEASD"), (rrfs.PARAM_SEARCH_STRINGS, "TSNOWP")):
            self.assertIn(":PRES:surface:", search.values())
            self.assertRegex(f":{water}:surface:11-12 hour acc fcst:", search["snow_water"])
            self.assertNotRegex(f":{water}:surface:12 hour fcst:", search["snow_water"])

    def test_rolling_sum_and_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "rrfs_20261216_00_f012.grib2"
            def save(h):
                np.savez(kuchera.increment_path(base, "rrfs", "2026121600", h), inches=np.array([float(h)]))
            for hour in range(1, 13):
                if hour != 4:
                    save(hour)
            keys = list(kuchera.PRODUCTS)
            partial = kuchera.totals(source, 12, {}, keys)
            self.assertEqual(set(partial), {"kuchera_6hr"})
            self.assertEqual(partial["kuchera_6hr"][0], 57)
            save(4)
            both = kuchera.totals(source, 12, {}, keys)
            self.assertEqual(both["kuchera_12hr"][0], 78)
            np.testing.assert_array_equal(both["kuchera_6hr"], partial["kuchera_6hr"])
            early = kuchera.totals(base / "rrfs_20261216_00_f002.grib2", 2, {}, keys)
            self.assertEqual(early["kuchera_12hr"][0], 3)

    def test_archived_legends_are_distinct(self):
        client = TestClient(app)
        path = "/api/legend/kuchera_6hr"
        self.assertIn("Kuchera", client.get(path).json()["label"])
        older = client.get(path + "?legacy_snow=1").json()
        self.assertIn("Variable-Ratio", older["label"])
        self.assertNotIn("Kuchera", older["annotation"])


class BlendSnowTests(unittest.TestCase):
    def test_native_ratio_not_a_percentile(self):
        rows = ("1:0:d=2026121518:SNOWLR:surface:12 hour fcst:50% level\n"
                "2:100:d=2026121518:SNOWLR:surface:12 hour fcst:")
        self.assertEqual(nbm.inventory(rows, "2026121518", 12, "core"), {"snow_ratio": (100, None)})
        self.assertFalse(kuchera.PRODUCTS.keys() & nbm.PRODUCTS.keys())

    def test_two_complete_windows_from_the_same_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch("eccodes.codes_grib_new_from_file", return_value=1), \
                patch("eccodes.codes_release"), patch("pipeline.processor._extract_field") as extract:
            def grid(hour, start, inches):
                return SimpleNamespace(lat=np.array([40]), lon=np.array([260]),
                                       values=np.array([inches*.0254, np.nan]),
                                       valid_time=datetime(2026, 12, 16, hour), start_step=start)
            latest = nbm.cache_path(Path(tmp), "2026121600", 12, "snow_12h")
            latest.parent.mkdir(parents=True)
            latest.touch()
            extract.return_value = grid(12, 6, 2.5)
            with self.assertRaises(FileNotFoundError):
                nbm.decode(latest, "snow_12h", 12)
            nbm.cache_path(Path(tmp), "2026121600", 6, "snow_6h").touch()
            extract.side_effect = [grid(12, 6, 2.5), grid(6, 0, 1.5)]
            total = nbm.decode(latest, "snow_12h", 12)
            self.assertEqual(total["start_step"], 0)
            np.testing.assert_allclose(total["data"], [4.0, np.nan])
            extract.side_effect = [grid(12, 6, 2.5), grid(6, 3, 1.5)]
            with self.assertRaises(ValueError):
                nbm.decode(latest, "snow_12h", 12)
