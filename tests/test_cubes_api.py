"""Unit tests for the read-only /api/cubes endpoints."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from web import cubes_api


def _build_fixture_tree(root: Path) -> None:
    data = root / "data"
    (data / "cycles").mkdir(parents=True)
    (data / "digests" / "gfs").mkdir(parents=True)
    (data / "digests" / "ecmwf").mkdir(parents=True)
    (data / "bundles" / "gfs").mkdir(parents=True)
    (data / "ens" / "grand").mkdir(parents=True)
    (data / "ens" / "gefs").mkdir(parents=True)
    (data / "verify").mkdir(parents=True)

    (root / "setup_matrix.json").write_text(
        json.dumps({"matrix": {"synoptic_general": {"ecmwf": 1.0, "gfs": 0.7}}}),
        encoding="utf-8",
    )

    for cyc, mean_qpf in (("2026120700", 0.01), ("2026120706", 0.02)):
        (data / "cycles" / f"{cyc}.json").write_text(
            json.dumps(
                {
                    "cycle": cyc,
                    "members": {"gfs": cyc, "ecmwf": "2026120700"},
                    "tables": {"Lincoln": {"qpf24": mean_qpf}},
                }
            ),
            encoding="utf-8",
        )
        (data / "cycles" / f"{cyc}.txt").write_text(f"CYCLE {cyc} Lincoln {mean_qpf}\n", encoding="utf-8")

    (data / "digests" / "gfs" / "2026120706.json").write_text(
        json.dumps({"model": "gfs", "run": "2026120706", "lows": []}),
        encoding="utf-8",
    )
    (data / "digests" / "gfs" / "2026120706.txt").write_text("GFS DIGEST 2026120706\n", encoding="utf-8")
    (data / "digests" / "ecmwf" / "2026120700.txt").write_text("ECMWF DIGEST 2026120700\n", encoding="utf-8")

    (data / "bundles" / "gfs" / "dprog_KLNK.json").write_text(
        json.dumps({"model": "gfs", "site": "KLNK", "runs": ["2026120700", "2026120706"]}),
        encoding="utf-8",
    )
    (data / "bundles" / "gfs" / "2026120706.json").write_text(
        json.dumps(
            {
                "schema": "wx-bundle-v1",
                "model": "gfs",
                "run": "2026120706",
                "sites": {"KLNK": {"grid_km": 11.2}, "KOMA": {"grid_km": 8.4}},
                "profile": {"KLNK": {"levels": [850, 500]}, "KOMA": {"levels": [850, 500]}},
                "neighbourhood": {"KLNK": {"points": {"r40": 7}}, "KOMA": {"points": {"r40": 6}}},
                "features": {
                    "KLNK": [{"fxx": 0, "valid": "2026-12-07T06Z"}, {"fxx": 6, "valid": "2026-12-07T12Z"}, {"fxx": 12, "valid": "2026-12-07T18Z"}],
                    "KOMA": [{"fxx": 0, "valid": "2026-12-07T06Z"}],
                },
                "soundings": {
                    "schema": "wx-sound-v1",
                    "note": "test",
                    "KLNK": {"elev_m": 372, "frames": {"0": {}}},
                    "KOMA": {"elev_m": 299, "frames": {"0": {}}},
                },
            }
        ),
        encoding="utf-8",
    )

    (data / "ens" / "grand" / "latest.json").write_text(
        json.dumps(
            {
                "schema": "wx-ens-grand-v1",
                "created": "2026-12-07T12:00:00Z",
                "run": "2026120706",
                "parts": {"gefs": "2026120706"},
                "weighting": "equal",
                "sites": {"KLNK": {"tmax": {}}, "KOMA": {"tmax": {}}},
                "clusters": {"k": 2, "clusters": []},
            }
        ),
        encoding="utf-8",
    )
    (data / "ens" / "gefs" / "2026120706.json").write_text(
        json.dumps({"run": "2026120706", "sites": {"KLNK": {}}}),
        encoding="utf-8",
    )

    db_path = data / "verify" / "verify.db"
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE fc(source TEXT, site TEXT, issued_at TEXT, cycle TEXT, element TEXT, valid_date TEXT,
          start_utc TEXT, end_utc TEXT, lead_day INTEGER, value REAL, version TEXT, meta TEXT);
        CREATE TABLE obs_win(site TEXT, element TEXT, start_utc TEXT, end_utc TEXT, value REAL, info TEXT, computed_at TEXT);
        CREATE TABLE fc_ctx(source TEXT, issued_at TEXT, cycle TEXT, kind TEXT, version TEXT, runs TEXT);
        """
    )
    con.execute(
        "INSERT INTO fc VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("baseline", "KLNK", "2026-12-07T12:00:00Z", "2026120712", "tmax", "2026-12-07",
         "2026-12-07T13:00:00Z", "2026-12-08T01:00:00Z", 1, 47.5, "v1", '{"w":{"gfs":0.5}}'),
    )
    con.execute(
        "INSERT INTO fc VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("consensus", "KLNK", "2026-12-07T12:00:00Z", "2026120712", "tmax", "2026-12-07",
         "2026-12-07T13:00:00Z", "2026-12-08T01:00:00Z", 1, 46.8, "v1", "{}"),
    )
    con.execute(
        "INSERT INTO fc_ctx VALUES (?,?,?,?,?,?)",
        ("baseline", "2026-12-07T12:00:00Z", "2026120712", "cycle", "v1", '{"gfs":"2026120706"}'),
    )
    con.execute(
        "INSERT INTO fc_ctx VALUES (?,?,?,?,?,?)",
        ("consensus", "2026120712:00:00Z", "2026120712", "cycle", "v1", '{"gfs":"2026120706"}'),
    )
    # Two valid dates for EWMA bias test: day 1 err = +2.0, day 2 err = +4.0
    # ewma_1 = (2/21)*2.0 = 0.190476..., ewma_2 = (19/21)*ewma_1 + (2/21)*4.0 = 0.553287... -> 0.55
    for vd, su, eu, fv, ov in (
        ("2026-12-05", "2026-12-05T13:00:00Z", "2026-12-06T01:00:00Z", 42.0, 40.0),
        ("2026-12-06", "2026-12-06T13:00:00Z", "2026-12-07T01:00:00Z", 44.0, 40.0),
    ):
        con.execute(
            "INSERT INTO fc VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            ("model:gfs", "KLNK", f"{vd}T06:00:00Z", vd.replace("-", "") + "06", "tmax", vd, su, eu, 1, fv, "v1", "{}"),
        )
        con.execute(
            "INSERT INTO obs_win VALUES (?,?,?,?,?,?,?)",
            ("KLNK", "tmax", su, eu, ov, "ok", f"{vd}T02:00:00Z"),
        )
    con.commit()
    con.close()


class CubesApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _build_fixture_tree(self.root)
        app = FastAPI()
        app.include_router(cubes_api.router)
        self.patcher = patch.object(cubes_api, "CUBES_DIR", self.root)
        self.patcher.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.patcher.stop()
        self.tmp.cleanup()

    def test_index_and_cycles(self) -> None:
        r = self.client.get("/api/cubes")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["latest_cycle"], "2026120706")
        self.assertEqual(body["models"]["gfs"]["latest_digest"], "2026120706")
        self.assertTrue(body["models"]["gfs"]["has_dprog"])
        self.assertEqual(body["ensembles"]["grand"], "2026120706")

        r = self.client.get("/api/cubes/cycles")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["cycles"], ["2026120706", "2026120700"])

        r = self.client.get("/api/cubes/cycles/latest?format=txt")
        self.assertEqual(r.status_code, 200)
        self.assertIn("CYCLE 2026120706", r.text)
        self.assertEqual(r.headers["cache-control"], "public, max-age=60")

        r = self.client.get("/api/cubes/cycles/2026120700?format=json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["cycle"], "2026120700")
        self.assertEqual(r.headers["cache-control"], "public, max-age=3600")

    def test_digests_and_bundles(self) -> None:
        r = self.client.get("/api/cubes/digests/gfs")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["latest"], "2026120706")

        r = self.client.get("/api/cubes/digests/gfs/latest?format=txt")
        self.assertEqual(r.status_code, 200)
        self.assertIn("GFS DIGEST 2026120706", r.text)

        r = self.client.get("/api/cubes/bundles/gfs/dprog")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["site"], "KLNK")

        r = self.client.get("/api/cubes/bundles/gfs/latest?site=klnk&include_profile=false")
        self.assertEqual(r.status_code, 200)
        b = r.json()
        self.assertEqual(list(b["sites"].keys()), ["KLNK"])
        self.assertNotIn("profile", b)
        self.assertIn("KLNK", b["soundings"])
        self.assertNotIn("KOMA", b["soundings"])
        self.assertEqual(b["soundings"]["schema"], "wx-sound-v1")

    def test_ensemble_verify_matrix_and_brief(self) -> None:
        r = self.client.get("/api/cubes/ensemble/grand?site=KLNK")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(list(r.json()["sites"].keys()), ["KLNK"])

        r = self.client.get("/api/cubes/verify/baseline?site=KLNK")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["baseline"]["rows"][0]["value"], 47.5)
        self.assertEqual(r.json()["consensus"]["rows"][0]["value"], 46.8)

        r = self.client.get("/api/cubes/verify/bias?site=KLNK")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["biases"]["gfs:tmax:d1"], {"bias": 0.55, "days": 2})

        r = self.client.get("/api/cubes/setup-matrix")
        self.assertEqual(r.status_code, 200)
        self.assertIn("matrix", r.json())

        r = self.client.get("/api/cubes/brief?site=KLNK&models=gfs,ecmwf")
        self.assertEqual(r.status_code, 200)
        brief = r.json()
        self.assertEqual(brief["city"], "Lincoln")
        self.assertEqual(brief["cycle"]["cycle"], "2026120706")
        self.assertEqual([f["fxx"] for f in brief["models"]["gfs"]["features"]], [0, 12])
        self.assertIn("GFS DIGEST", brief["models"]["gfs"]["digest_text"])
        self.assertIn("ECMWF DIGEST", brief["models"]["ecmwf"]["digest_text"])

    def test_invalid_inputs_and_traversal_rejected(self) -> None:
        for path, expected in (
            ("/api/cubes/digests/badmodel/latest", (404,)),
            ("/api/cubes/digests/gfs/notarun", (400,)),
            ("/api/cubes/bundles/gfs/2026120706?site=BAD!", (400,)),
            ("/api/cubes/bundles/gfs/2026120706?site=KXYZ", (404,)),
            ("/api/cubes/ensemble/unknown", (404,)),
            ("/api/cubes/cycles/..secrets", (400,)),
            ("/api/cubes/cycles/..%2F..%2Fetc", (400, 404)),
            ("/api/cubes/verify/baseline?site=KXYZ", (404,)),
        ):
            r = self.client.get(path)
            self.assertIn(r.status_code, expected, f"{path} returned {r.status_code}: {r.text}")


if __name__ == "__main__":
    unittest.main()
