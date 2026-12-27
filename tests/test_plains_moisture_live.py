"""Checks for national radar and station verification on shared support."""

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_moisture.score_live import evolution, gauge_counts, load_frame


class LiveTests(unittest.TestCase):
    def test_no_credit_for_moving_into_missing_coverage(self) -> None:
        past = np.zeros((45, 45), dtype="f")
        past[:15] = np.nan
        a = np.nan_to_num(past)
        a[22:29, 15:22] = 25.0
        past[22:29, 15:22] = 25.0
        b = np.zeros_like(a)
        b[20:24, 25:34] = 25.0
        now = b.copy()
        now[:15] = 35.0
        result = evolution(past, now, [a, a], [b, a])
        np.testing.assert_array_equal(result[:, 0, 0], 36)
        np.testing.assert_array_equal(result[:, 1, 0], 49)
        np.testing.assert_allclose(result[0, :, 3] / result[0, :, 4], 1.0)
        np.testing.assert_array_equal(result[1, :, 1], 0)

    def test_missing_station_neighbors_do_not_wrap(self) -> None:
        f = np.array([15.0, 20.0, 55.0])
        near = np.array([[0, -1], [1, 0]])
        obs = np.array([0.0, 0.01])
        np.testing.assert_array_equal(gauge_counts([f], near, obs), [[2, 1, 1, 1]])
        with self.assertRaises(ValueError):
            gauge_counts([f], near, obs * np.nan)

    def test_forecast_status_and_valid_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp) / "2026122623"
            here.mkdir()
            valid = int(datetime(2026, 12, 27, 12, tzinfo=UTC).timestamp() // 3600)
            info = {
                "hour": 13,
                "valid": valid,
                "computed_at": "2026-12-27T03:00:00+00:00",
            }
            plan = {
                "stamp": here.name,
                "methods": ["r27e", "physics"],
                "records": [info],
                "source": "issued",
            }
            planfile = here / "complete.json"
            planfile.write_text(json.dumps(plan))
            x = np.array([-3200, 2031], dtype=np.int16)
            frame = here / "f13.npz"
            np.savez(frame, meta=json.dumps(info), r27e=x, physics=x, published=x)
            f = load_frame(frame, "2026122712")
            self.assertEqual(f.source, "published")
            self.assertEqual(f.methods, ["published", "r27e", "physics"])
            np.testing.assert_allclose(f.fields[1], [-32.0, 20.31])
            with self.assertRaises(ValueError):
                load_frame(frame, "2026122713")
            plan["source"] = "reconstructed"
            planfile.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_frame(frame, "2026122712")
