"""Regression tests for NBM inventory selection, shared model readouts and legends."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.config import COLOR_SCALES, model_scale
from pipeline.models import nbm
from pipeline.nbm import _download
from scripts.audit_product_catalog import _frontend_catalog
from web import model_points


class BlendTests(unittest.TestCase):
    def test_inventory_selects_exact_intervals_levels_and_statistics(self):
        rows = [
            "TMP:surface:6 hour fcst:",
            "TMP:2 m above ground:6 hour fcst:ens std dev",
            "TMP:2 m above ground:6 hour fcst:",
            "APCP:surface:5-6 hour acc fcst:",
            "APCP:surface:0-6 hour acc fcst:prob >0.254:prob fcst 255/255",
            "APCP:surface:0-6 hour acc fcst:",
            "ASNOW:surface:0-6 hour acc@(fcst,dt=6 hour),missing=0:90% level",
            "TMP:2 m above ground:0-6 hour max fcst:10% level",
            "TMP:2 m above ground:6 hour fcst:10% level",
            "CEIL:cloud base:6 hour fcst:",
            "CEIL:cloud ceiling:6 hour fcst:",
        ]
        text = "\n".join(f"{i+1}:{10*i}:d=2026121518:{s}" for i, s in enumerate(rows))
        self.assertEqual(nbm.inventory(text, "2026121518", 6, "core"), {
            "temp_2m": (20, 29), "precip": (30, 39), "pop_6h": (40, 49),
            "precip_6h": (50, 59), "snow_6h_p90": (60, 69), "ceil": (100, None),
        })
        self.assertEqual(nbm.inventory(text, "2026121518", 6, "qmd"), {"temp_2m_p10": (80, 89)})
        self.assertFalse(nbm.inventory(text, "2026121518", 7, "core"))
        with self.assertRaises(ValueError):
            nbm.inventory(text, "2026121618", 6, "core")

    def test_rejects_full_file_and_invalid_range_before_reading_body(self):
        with TemporaryDirectory() as tmp, patch("pipeline.nbm._session") as session:
            target = Path(tmp) / "probe.grib2"
            response = session.return_value.get.return_value.__enter__.return_value
            response.headers = {"Content-Length": "32", "Content-Range": "bytes 50-81/100"}
            for status in (200, 206):
                response.status_code = status
                with self.assertRaises(ValueError):
                    _download("https://example.invalid", target, (10, 41))
                self.assertFalse(target.exists())

    def test_native_units_and_masking(self):
        with TemporaryDirectory() as tmp, patch("eccodes.codes_grib_new_from_file", return_value=1), \
                patch("eccodes.codes_release"), patch("pipeline.processor._extract_field") as extract:
            def values(name, data):
                path = nbm.cache_path(Path(tmp), "2026121518", 6, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                extract.return_value = SimpleNamespace(
                    lat=np.array([40]), lon=np.array([260]), values=np.array(data, dtype=float),
                    valid_time=datetime(2026, 12, 16, 0), start_step=0)
                return nbm.decode(path, name, 6)["data"]
            np.testing.assert_allclose(values("temp_2m_p90", [273.15]), [32])
            np.testing.assert_allclose(values("snow_6h", [.0254]), [1])
            np.testing.assert_allclose(values("precip_6h_p50", [25.4]), [1])
            np.testing.assert_allclose(values("snow_6h_gt4", [77, 9999]), [77, np.nan])
            np.testing.assert_allclose(values("ceil", [304.8, 88886]), [1000, np.nan])
            np.testing.assert_allclose(values("cape_p10", [-1, 2300]), [0, 2300])

    def test_all_blend_fields_have_controls_and_shared_styles(self):
        catalog = _frontend_catalog()["model_params"]
        self.assertEqual({key for key, models in catalog.items() if "nbm" in models}, set(nbm.PRODUCTS))
        for k, field in nbm.PRODUCTS.items():
            self.assertEqual(COLOR_SCALES[k]["unit"], COLOR_SCALES[field.style]["unit"])
        self.assertNotIn("frzlvl", nbm.PRODUCTS)
        self.assertEqual(model_scale("frzlvl", 6)["render"], "contour")
        current = model_scale("frzlvl", 7)
        self.assertNotIn("render", current)
        self.assertEqual(current["bounds"], list(range(0, 21001, 1000)))
        self.assertEqual(current["contours"]["levels"], list(range(2000, 20001, 2000)))

    def test_second_worker_reuses_field_and_respects_change(self):
        field = {"data": np.array([3.5]), "lat": np.array([42]), "lon": np.array([-97]),
                 "u": np.array([1]), "v": np.array([2]), "rotation": None}
        with TemporaryDirectory() as tmp, patch.object(model_points, "_SHARED_DIR", Path(tmp)):
            model_points._shared_decode(("frame", 1), lambda: field)
            hit = model_points._shared_decode(("frame", 1), lambda: self.fail("decoded twice"))
            self.assertEqual(hit["data"][0], 3.5)
            self.assertIsNone(hit["rotation"])
            self.assertIsNone(model_points._shared_decode(("frame", 2), lambda: None))
