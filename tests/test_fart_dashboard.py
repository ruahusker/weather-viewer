"""Tests for the public FART statistics pipeline."""
from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pipeline.fart_scorecard import field, moisture, publish, summarize
from scripts.fart_host import read_log
from scripts.fart_telemetry import rendering, snapshot


class ScorecardTests(unittest.TestCase):
    def test_pairwise_mask_trend_and_events(self):
        t = ["2026122601", "2026122602", "2026122701", "2026122702"]
        actual = {s: np.array([30., 35., np.nan]) for s in t}
        f = {s: np.array([33., 33., 0.]) for s in t}
        p = {t[0]: np.array([31., np.nan, 0.]), t[1]: np.array([30., 31., 0.]),
             t[2]: np.array([np.nan, np.nan, 0.])}
        pair = summarize(t, actual, f, p, "temp_2m")
        self.assertEqual((pair["n"], pair["hours"], pair["end"]), (3, 2, t[1]))
        self.assertEqual(pair["fart"]["misses"], 2)
        self.assertEqual(pair["peer"]["false"], 1)
        self.assertAlmostEqual(pair["fart"]["rmse"], (22/3)**.5, places=5)
        self.assertEqual(pair["trend"][0][:5], ["20261226", 3, 2.66667, 2.70801, 1.33333])
        self.assertEqual(pair["trend"][0][5], pair["peer"]["mae"])
        solo = summarize(t, actual, f, None, "temp_2m", True)
        self.assertEqual(solo["sites"], [[0, 4, 3, 3], [1, 4, -2, 2]])
        self.assertEqual(len(solo["trend"]), 4)
        self.assertIsNone(summarize(t, actual, f, {}, "temp_2m"))

    def test_change_uses_same_run(self):
        data = {("plains", 6, "temp_2m"): {"prev": 15, "now": 28},
                ("plains", 12, "temp_2m"): {"prev": 19, "now": 20}}
        self.assertEqual(field(data, "plains", 12, "change_temp_2m", ["now"], {"now": "prev"}), {"now": 5})
        self.assertEqual(moisture(30, 30, "rh"), 100)
        self.assertEqual(moisture(30, 20, "spread"), 10)

    def test_window_boundary(self):
        times = ["2026122500", "2026122501", "2026122600", "2026122601"]
        obs = {t: {"temp_2m": np.array([35.])} for t in times}
        data = {("plains", 12, "temp_2m"): {t: np.array([38.]) for t in times}}
        summary = {"updated_utc": "2026-12-26T00:00Z", "models": {"plains": {}}, "leads": [12],
                   "metrics": {k: {"label": k} for k in ("temp_2m", "dewpoint_2m", "wind_speed", "mslp")}}
        with tempfile.TemporaryDirectory() as tmp:
            publish(Path(tmp), datetime(2026, 12, 26, tzinfo=UTC), (("24h", 24),),
                    [{"id": "ABC", "lat": 42, "lon": -99}], data, obs, summary)
            card = json.loads((Path(tmp) / "fart-24h.json").read_text())
            row = card["scores"]["temp_2m"]["12"]["plains"]
            self.assertEqual((row["n"], row["start"], row["end"]), (2, times[1], times[2]))


class LiveTests(unittest.TestCase):
    def test_log_private_and_member_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private-name.log"
            path.write_text("training device mps\nV9 m1 16000/16000 raw=3 ema=4\n"
                            "V9 m2 1/16000 raw=6 ema=7\nV9 m2 step 500/16000 elapsed=9s\n")
            sample = read_log(path)
            self.assertEqual(sample["history"], [[1, 7]])
            self.assertEqual((sample["member"], sample["step"]), ("2", 500))
            self.assertNotIn("private", json.dumps(sample))
            path.write_text("m1[B] step 1600/3000 maxF=96 loss=9.2000\n")
            self.assertEqual(read_log(path)["stage"], "B")
            path.write_text("2026 day=2026-07-28 cyc=836/1460 (ok=836, last cov=59.4%)\n")
            self.assertEqual(read_log(path)["history"], [[836, 59.4]])

    def test_ignore_old_cycle_and_stale_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "plains"
            d.mkdir()
            (d / "publisher.json").write_text(json.dumps(dict(stamp="2026122601", started=5,
                                                             updated=6, state="running", horizon=84)))
            (d / "progress.json").write_text(json.dumps(dict(stamp="2026122600", phase="render", updated=6)))
            self.assertEqual(snapshot(Path(tmp), 10)["phase"], "starting")
            self.assertEqual(snapshot(Path(tmp), 120)["state"], "stale")

    def test_partial_hours_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            layer = d / "build-1/maps/temp_2m"
            layer.mkdir(parents=True)
            for name in ("f00.png", "f01.webp", "f02.webp", "secret.bin"):
                (layer / name).touch()
            (d / "build-1/frame-1.json").touch()
            items = rendering(d, d, {0}, 1)
            self.assertEqual([(r["lead"], r["written"]) for r in items], [(1, True), (2, False)])
