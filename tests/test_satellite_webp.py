"""Satellite publication, mixed-format playback, and retention checks."""
import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import xarray as xr

from pipeline.satellite.frame_index import FrameIndex
from pipeline.satellite.images import frame_filename, image_exists
from pipeline.satellite.satellite_renderer import SatelliteRenderer, write_frame_meta
from pipeline.satellite.scheduler import SatelliteScheduler
from web import app as api


class SatelliteWebpTests(TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sat = self.root / "satellite"
        self.renderer = SatelliteRenderer(self.sat)
        self.index = FrameIndex(self.renderer.meta_dir, self.sat / "manifests", self.root)
        self.now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    def test_format_follows_product_even_for_explicit_legacy_names(self) -> None:
        dataset = xr.Dataset(
            {"Temp": (("y", "x"), np.full((4, 4), 400.0)),
             "TPW": (("y", "x"), np.full((4, 4), 20.0))},
            coords={"x": np.linspace(-.05, -.04, 4), "y": np.linspace(.1, .09, 4)},
            attrs={"platform_ID": "G19", "time_coverage_start": self.now.isoformat()},
        )
        for product, supplied, expected in [("fire", ".webp", "PNG"), ("pwat", ".png", "WEBP")]:
            stem = "goes19_" + product + self.now.strftime("_%Y%j_%H%M")
            result = self.renderer.render_l2_product(dataset, product, filename=stem + supplied)
            meta = json.loads((self.renderer.meta_dir / (stem + ".json")).read_text())
            self.assertEqual(self.root / meta["png_path"], result.png_path)
            with Image.open(result.png_path) as image:
                self.assertEqual(image.format, expected)
                self.assertEqual(image.size, (1200, 579))
                image.load()
            self.assertFalse((self.renderer.png_dir / (stem + supplied)).exists())
        self.assertFalse(list(self.renderer.png_dir.glob("*.tmp")))

    def test_retained_regional_png_counts_as_current(self) -> None:
        scheduler = object.__new__(SatelliteScheduler)
        scheduler.sat_renderer = self.renderer
        scheduler.config = {"regions": {"plains": {
            "products": ["vis_1km"], "west": -101, "east": -95, "south": 33, "north": 47,
        }}}
        name = frame_filename("vis_1km", "goes19_vis_1km_2026349_1811")
        self.assertTrue(name.endswith(".webp"))
        region = scheduler._regional_filename(name, "plains")
        image = self.renderer.png_dir / region
        image.with_suffix(".png").touch()
        meta = self.renderer.meta_dir / image.with_suffix(".json").name
        meta.write_text(json.dumps({"native_resolution": True, "source_product": "ABI-L2-CMIP"}))
        for ext in [".png", ".webp"]:
            if ext == ".webp":
                image.with_suffix(".png").rename(image)
            self.assertTrue(image_exists(image))
            self.assertFalse(scheduler._missing_regional_renders("vis_1km", name))
            self.assertFalse(scheduler._missing_cmip_regional_renders("vis_1km", name))
        image.unlink()
        self.assertTrue(scheduler._missing_cmip_regional_renders("vis_1km", name))

    def test_manifest_rebuild_api_and_pruning_across_format_change(self) -> None:
        paths = []
        for minutes, ext in [(5, ".png"), (0, ".webp")]:
            ts = self.now - timedelta(minutes=minutes)
            stem = ts.strftime("goes19_ir_%Y%j_%H%M")
            path = self.renderer.png_dir / (stem + ext)
            path.touch()
            paths.append(str(path.relative_to(self.root)))
            write_frame_meta(self.renderer.meta_dir / (stem + ".json"),
                             {"product": "ir", "satellite": "G19", "png_path": paths[-1],
                              "timestamp": ts.strftime("%Y-%jT%H:%M:%SZ")})
        self.assertEqual(self.index.rebuild(), (2, 0))
        self.assertEqual(self.index.flush_manifests(), 1)
        with patch.object(api, "SATELLITE_RENDERED_DIR", self.sat):
            response = asyncio.run(api.get_satellite_frames("goes19", "ir", region=None))
            self.assertEqual([f["png_path"] for f in json.loads(response.body)], paths)
            latest = asyncio.run(api.get_latest_satellite("goes19", "ir", region=None))
            self.assertEqual(json.loads(latest.body)["png_path"], paths[-1])
        self.assertEqual(self.index.prune("goes19", "ir", None, keep=1, max_age_seconds=3600), 1)
        self.assertFalse((self.root / paths[0]).exists())
        self.assertTrue((self.root / paths[1]).is_file())

    def test_bounds_fallback_excludes_other_bands_and_crops(self) -> None:
        (self.sat / "goes19_ir_bounds.json").write_text("{}")
        for name in ("ir_2026349_2101.png", "ir_2026349_2106.webp", "ir_2026349_2111_plains.webp",
                     "ir_native_2026349_2116.webp"):
            (self.renderer.png_dir / ("goes19_" + name)).touch()
        with patch.object(api, "SATELLITE_RENDERED_DIR", self.sat), patch.object(api, "RENDERED_DIR", self.root):
            response = asyncio.run(api.get_latest_satellite("goes19", "ir", region=None))
            self.assertEqual(json.loads(response.body)["filename"], "goes19_ir_2026349_2106.webp")
