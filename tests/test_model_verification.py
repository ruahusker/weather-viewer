"""Unit tests for rolling model accuracy verification and /api/verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from pipeline import model_verification as mv


class ModelVerificationTests(unittest.TestCase):
    def test_normalize_lon_wraps_0_360_to_neg180_180(self) -> None:
        lons = np.array([0.0, 90.0, 180.0, 260.0, 359.5, -97.5])
        out = mv.normalize_lon(lons)
        np.testing.assert_allclose(out, [0.0, 90.0, -180.0, -100.0, -0.5, -97.5], atol=1e-6)

    def test_grid_lookup_matches_global_0_360_and_masks_out_of_domain(self) -> None:
        lats = np.linspace(30.0, 45.0, 16)
        lons = np.linspace(255.0, 275.0, 21)  # [-105, -85] in 0..360 convention
        st_lats = np.array([39.0, 40.0])
        st_lons = np.array([-97.0, -122.0])  # second is outside grid
        rows, cols, valid = mv._build_grid_lookup(lats, lons, st_lats, st_lons, max_deg=0.75)
        self.assertTrue(bool(valid[0]))
        self.assertFalse(bool(valid[1]))
        self.assertAlmostEqual(float(lats[rows[0]]), 39.0)
        self.assertAlmostEqual(float(mv.normalize_lon(lons[cols[0]])), -97.0)

    def test_matched_pair_fairness_excludes_unmatched_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sites_path = tdir / "sites.json"
            obs_dir = tdir / "obs"
            obs_dir.mkdir()
            db_path = tdir / "forecasts.sqlite"
            summary_path = tdir / "summary.json"

            # Two US ASOS stations
            sites_path.write_text(json.dumps({
                "surface": [
                    {"id": "AAA", "lat": 39.0, "lon": -97.0, "asos": True, "country": "US"},
                    {"id": "BBB", "lat": 40.0, "lon": -96.0, "asos": True, "country": "US"},
                ]
            }))

            now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
            v_common = (now - timedelta(hours=2)).strftime("%Y%m%d%H")
            v_hrrr_only = (now - timedelta(hours=1)).strftime("%Y%m%d%H")

            for v_utc, tvals in ((v_common, [50.0, 60.0]), (v_hrrr_only, [55.0, 65.0])):
                obs = np.full((2, 16), np.nan, dtype=np.float32)
                obs[:, 0] = tvals
                obs[:, 1] = [40.0, 50.0]
                obs[:, 4] = [10.0, 12.0]
                obs[:, 6] = [13.0, 15.0]  # 1013, 1015 hPa
                np.save(obs_dir / f"{v_utc}.npy", obs)

            _, _, _, _, st_hash = mv.load_stations(sites_path)
            conn = mv._open_db(db_path, st_hash)
            # At v_common: FART err = +1.0, HRRR err = +2.0 (FART wins by -1.0)
            # At v_hrrr_only (no FART): HRRR err = +10.0 (must NOT pollute matched!)
            rows = [
                ("plains", "r1", 6, v_common, "temp_2m", mv.pack_values(np.array([51.0, 61.0], np.float32))),
                ("hrrr", "r1", 6, v_common, "temp_2m", mv.pack_values(np.array([52.0, 62.0], np.float32))),
                ("hrrr", "r2", 6, v_hrrr_only, "temp_2m", mv.pack_values(np.array([65.0, 75.0], np.float32))),
                # MSLP offset check: obs is 13+1000=1013, 15+1000=1015
                ("plains", "r1", 6, v_common, "mslp", mv.pack_values(np.array([1014.0, 1014.0], np.float32))),
            ]
            conn.executemany(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
            conn.close()

            summary = mv.build_summary(
                db_path=db_path, sites_path=sites_path, obs_dir=obs_dir, summary_path=summary_path
            )
            self.assertEqual(summary["stations_count"], 2)
            self.assertEqual(summary["hours_collected"], 2)
            self.assertTrue(summary_path.is_file())

            w24 = summary["windows"]["24h"]
            hrrr_matched = w24["matched"]["temp_2m"]["hrrr"]["6"]
            hrrr_all = w24["all"]["temp_2m"]["hrrr"]["6"]
            self.assertAlmostEqual(hrrr_matched["mae"], 2.0, places=3)
            self.assertAlmostEqual(hrrr_matched["fart_mae"], 1.0, places=3)
            self.assertAlmostEqual(hrrr_matched["delta_vs_fart"], 1.0, places=3)
            self.assertEqual(hrrr_matched["n_pairs"], 2)
            self.assertEqual(hrrr_matched["n_cycles"], 1)
            self.assertAlmostEqual(hrrr_all["mae"], 6.0, places=3)
            self.assertEqual(hrrr_all["n_pairs"], 4)
            # MSLP unit alignment (+1000 offset)
            p_mslp = w24["matched"]["mslp"]["plains"]["6"]
            self.assertAlmostEqual(p_mslp["mae"], 1.0, places=3)
            self.assertAlmostEqual(p_mslp["bias"], 0.0, places=3)

    def test_api_verification_endpoint_serves_summary_and_placeholder(self) -> None:
        from web import app as web_app

        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "summary.json"
            with mock.patch.object(web_app, "_VERIFICATION_SUMMARY", summary_path):
                web_app._verification_cache = (None, None)
                client = TestClient(web_app.app)
                r0 = client.get("/api/verification")
                self.assertEqual(r0.status_code, 200)
                self.assertTrue(r0.json()["collecting"])

                payload = {
                    "collecting": False,
                    "updated_utc": "2026-12-25T15:00:00Z",
                    "stations_count": 655,
                    "hours_collected": 12,
                    "leads": [1, 6, 12],
                    "models": {"plains": {"label": "FART", "color": "#38bdf8", "desc": ""}},
                    "metrics": {"temp_2m": {"label": "2m Temp", "unit": "°F"}},
                    "windows": {},
                }
                summary_path.write_text(json.dumps(payload))
                r1 = client.get("/api/verification")
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["stations_count"], 655)
                self.assertEqual(r1.headers.get("cache-control"), "public, max-age=300")

    def test_plains_active_version_and_model_status_privacy(self) -> None:
        from web import app as web_app

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            conf = tdir / "preview.conf"
            promo = tdir / "plains" / "conus" / "promotion"
            (promo / "r12").mkdir(parents=True)
            (promo / "r11").mkdir(parents=True)
            text = (
                "Environment=WX_PLAINS_DAILY_HOST=exampleuser@192.0.2.10 "
                "WX_PLAINS_DAILY_VERSION=fart-conus-v2a\n"
            )
            conf.write_text(text)
            (promo / "r12" / "preview.conf").write_text(text)
            (promo / "r11" / "preview.conf").write_text("different\n")

            with (
                mock.patch.object(web_app, "_PLAINS_PREVIEW_CONF", conf),
                mock.patch.object(web_app, "DATA_DIR", tdir),
            ):
                web_app._plains_version_cache = (None, None)
                self.assertEqual(web_app._plains_active_version(), "v2a · r12")

                fake_status = [
                    {"name": "plains", "status": "idle", "last_run": "2026122515"},
                    {"name": "hrrr", "status": "idle", "last_run": "2026122515"},
                ]
                with (
                    mock.patch.object(web_app, "_get_model_status", return_value=fake_status),
                    mock.patch.object(web_app, "_read_status_file", return_value={}),
                ):
                    client = TestClient(web_app.app)
                    resp = client.get("/api/model-status")
                    self.assertEqual(resp.status_code, 200)
                    body = resp.text
                    self.assertNotIn("exampleuser", body)
                    self.assertNotIn("192.0.2.10", body)
                    by_name = {m["name"]: m for m in resp.json()}
                    self.assertEqual(by_name["plains"]["version"], "v2a · r12")
                    self.assertNotIn("version", by_name["hrrr"])


if __name__ == "__main__":
    unittest.main()
