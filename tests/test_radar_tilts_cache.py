"""Tests for precomputed per-site radar tilt caching."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from pipeline.radar.renderer import (
    read_site_tilts_cache,
    site_tilts_cache_path,
    write_site_tilts_cache,
)
from web import app as api


class RadarTiltsCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rendered_dir = self.root / "rendered"
        self.cache_dir = self.root / "cache"
        self.rendered_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_and_read_roundtrip_normalizes_tilts(self):
        raw = self.cache_dir / "KSHV" / "Level2_KSHV_20261204_1722.ar2v"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b"ar2v-data")

        written = write_site_tilts_cache(
            "KSHV", raw, [1.48, 0.51, 0.5, 2.4, 1.52], output_dir=self.rendered_dir
        )
        self.assertEqual(written, site_tilts_cache_path("KSHV", output_dir=self.rendered_dir))
        self.assertTrue(written.exists())
        self.assertEqual(
            read_site_tilts_cache("KSHV", raw, output_dir=self.rendered_dir),
            [0.5, 1.5, 2.4],
        )

    def test_ignores_chunkbin_files(self):
        raw_chunk = self.cache_dir / "KSHV" / "KSHV_20261204_172200_001.chunkbin"
        raw_chunk.parent.mkdir(parents=True, exist_ok=True)
        raw_chunk.write_bytes(b"chunk-data")

        written = write_site_tilts_cache("KSHV", raw_chunk, [0.5], output_dir=self.rendered_dir)
        self.assertIsNone(written)
        self.assertFalse(site_tilts_cache_path("KSHV", output_dir=self.rendered_dir).exists())

    def test_invalidates_when_newer_scan_or_mtime_changes(self):
        site_dir = self.cache_dir / "KCLE"
        site_dir.mkdir(parents=True, exist_ok=True)
        raw_old = site_dir / "Level2_KCLE_20261204_1715.ar2v"
        raw_old.write_bytes(b"scan-1")
        write_site_tilts_cache("KCLE", raw_old, [0.5, 1.5], output_dir=self.rendered_dir)

        raw_new = site_dir / "Level2_KCLE_20261204_1720.ar2v"
        raw_new.write_bytes(b"scan-2")
        self.assertIsNone(read_site_tilts_cache("KCLE", raw_new, output_dir=self.rendered_dir))

        os.utime(raw_old, ns=(raw_old.stat().st_atime_ns, raw_old.stat().st_mtime_ns + 1_000_000))
        self.assertIsNone(read_site_tilts_cache("KCLE", raw_old, output_dir=self.rendered_dir))

    def test_api_uses_cached_tilts_without_parsing_and_populates_on_miss(self):
        site_dir = self.cache_dir / "KSHV"
        site_dir.mkdir(parents=True, exist_ok=True)
        raw = site_dir / "Level2_KSHV_20261204_1722.ar2v"
        raw.write_bytes(b"ar2v-bytes")

        with patch.object(api, "RADAR_RENDERED_DIR", self.rendered_dir), \
             patch.object(api, "RADAR_CACHE_DIR", self.cache_dir), \
             TestClient(api.app) as client:
            # Cold miss: calls read_volume_tilts once and writes tilt cache
            with patch("pipeline.radar.parser.read_volume_tilts", return_value=[0.5, 1.5, 3.1]) as mock_read:
                resp = client.get("/api/radar/tilts/KSHV")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"site": "KSHV", "tilts": [0.5, 1.5, 3.1]})
                self.assertEqual(mock_read.call_count, 1)

            cache_file = site_tilts_cache_path("KSHV", output_dir=self.rendered_dir)
            self.assertTrue(cache_file.exists())
            payload = json.loads(cache_file.read_text())
            self.assertEqual(payload["raw_name"], raw.name)
            self.assertEqual(payload["tilts"], [0.5, 1.5, 3.1])

            # Subsequent call (even with fresh RAM caches / heavy job queue): zero parsing
            with patch("pipeline.radar.parser.read_volume_tilts", side_effect=AssertionError("should not parse")):
                resp2 = client.get("/api/radar/tilts/KSHV")
                self.assertEqual(resp2.status_code, 200)
                self.assertEqual(resp2.json(), {"site": "KSHV", "tilts": [0.5, 1.5, 3.1]})

    def _write_radar_meta(self, meta_dir: Path, site: str, timestamp: str, tilt: float):
        stem = f"{site}_REF_{tilt:.1f}_{timestamp}"
        (meta_dir / f"{stem}.json").write_text(json.dumps({
            "site": site,
            "timestamp": timestamp,
            "tilt": tilt,
            "bounds": {"south": 30, "north": 35, "west": -92, "east": -87,
                       "center_lat": 32.3, "center_lon": -90.0, "max_range_km": 460},
            "png_path": f"radar/png/{stem}.png",
            "field": "reflectivity",
        }))

    def test_base_tilt_query_includes_sub_half_degree_scans_and_excludes_upper_tilts(self):
        meta_dir = self.rendered_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        for ts, tilt in [
            ("20261204_170000", 0.3),
            ("20261204_170500", 0.3),
            ("20261204_171000", 0.3),
            ("20261204_171000", 1.3),
        ]:
            self._write_radar_meta(meta_dir, "KDGX", ts, tilt)

        with patch.object(api, "RADAR_RENDERED_DIR", self.rendered_dir), \
             TestClient(api.app) as client:
            resp = client.get("/api/radar/frames/KDGX/REF?tilt=0.5")
            self.assertEqual(resp.status_code, 200)
            frames = resp.json()
            self.assertEqual([f["timestamp"] for f in frames], [
                "20261204_170000", "20261204_170500", "20261204_171000",
            ])
            self.assertEqual([f["tilt"] for f in frames], [0.3, 0.3, 0.3])

            upper = client.get("/api/radar/frames/KDGX/REF?tilt=1.3")
            self.assertEqual(upper.status_code, 200)
            self.assertEqual(
                [(f["timestamp"], f["tilt"]) for f in upper.json()],
                [("20261204_171000", 1.3)],
            )

    def test_base_tilt_query_bridges_vcp_shift_and_dedupes_same_timestamp(self):
        meta_dir = self.rendered_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        for ts, tilt in [
            ("20261204_164500", 0.5),
            ("20261204_165000", 0.5),
            ("20261204_165600", 0.2),
            ("20261204_170100", 0.2),
            ("20261204_170100", 0.5),
            ("20261204_170700", 0.2),
            ("20261204_170700", 0.9),
        ]:
            self._write_radar_meta(meta_dir, "KRAX", ts, tilt)

        with patch.object(api, "RADAR_RENDERED_DIR", self.rendered_dir), \
             TestClient(api.app) as client:
            resp = client.get("/api/radar/frames/KRAX/REF?tilt=0.5")
            self.assertEqual(resp.status_code, 200)
            frames = resp.json()
            self.assertEqual(
                [(f["timestamp"], f["tilt"]) for f in frames],
                [
                    ("20261204_164500", 0.5),
                    ("20261204_165000", 0.5),
                    ("20261204_165600", 0.2),
                    ("20261204_170100", 0.5),
                    ("20261204_170700", 0.2),
                ],
            )


if __name__ == "__main__":
    unittest.main()
