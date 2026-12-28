"""Checks for matched ASOS event and wind comparisons."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_astra import direct_surface as s


class SurfaceChecks(unittest.TestCase):
    def test_reports_and_dry_control(self) -> None:
        actual = np.array([0, 0.254, 0.762, np.nan, 2.54, 0.0, 6.0])
        base = np.array([0, 0, 0.254, 7.0, 3.0, 0.254, 0.0])
        pred = {
            "hold": np.array([0, 0.254, 0.508, 0.0, 0.0, 0.0, np.nan]),
            "r29a": base,
            "astra": base,
        }
        out = s.wet(actual, pred, 0.01)
        self.assertEqual(out["dry"]["reports"], 5)
        self.assertEqual(out["astra"]["observed"], 3)
        self.assertEqual(out["r29a"]["hits"], 2)
        self.assertEqual(out["r29a"]["false"], 1)
        self.assertIsNone(out["dry"]["far"])
        self.assertEqual(out["dry"]["wet"]["n"], 3)
        self.assertEqual(s.wet(actual, pred, 0.1)["hold"]["missed"], 1)
        base[3] = np.nan
        with self.assertRaises(ValueError):
            s.wet(actual, pred, 0.01)

    def test_accumulation_needs_every_interval(self) -> None:
        rain = np.array([[0.254, np.nan, 0], [0, 4, 0.254]])
        x = {"observed": {"rain": rain}, "hold": {"rain": np.zeros_like(rain)}}
        for k in ("r29a", "astra"):
            x[k] = {"qpf": np.cumsum(np.nan_to_num(rain), axis=0)}
        q = s.totals(x, 2)["0.01"]
        self.assertEqual(q["r29a"]["reports"], 2)
        self.assertEqual(q["r29a"]["hits"], 2)
        self.assertEqual(q["r29a"]["wet"]["mae"], 0.0)
        self.assertAlmostEqual(q["dry"]["all"]["mae"], 0.254)

    def test_north_and_bearing_wrap(self) -> None:
        speed = np.full(4, 4.0)
        headings = np.array([0.0, 90.0, 180.0, 270.0])
        uv = s.components(speed, headings)
        np.testing.assert_allclose(uv, [[0, -4], [-4, 0], [0, 4], [4, 0]], atol=1e-8)
        speed = np.array([5.0, 0.2, 3.0, 4.0])
        obs = s.components(speed, np.array([359.0, 150.0, 100.0, 0.0]))
        v = {"u": obs[:, 0], "v": obs[:, 1], "speed": speed}
        result = s.vectors(
            {
                "observed": v,
                "astra": v,
                "hold": v,
                "r29a": {
                    "direction": np.array([1.0, np.nan, np.nan, 0.0]),
                    "speed": speed,
                },
            }
        )
        self.assertEqual(result["r29a"]["n"], 3)
        self.assertEqual(result["hold"]["bearing_n"], 2)
        self.assertAlmostEqual(result["r29a"]["mean_angle_deg"], 1.0)
        self.assertEqual(result["astra"]["mean_error_mps"], 0.0)

    def test_station_report_remains_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "actual.npy"
            data = np.full((6, 16), np.nan)
            np.save(src, data)
            sig = hashlib.sha256(src.read_bytes()).hexdigest()
            np.testing.assert_array_equal(s.read_pinned(src, sig, root / "saved"), data)
            np.save(src, np.ones((6, 16)))
            np.testing.assert_array_equal(s.read_pinned(src, sig, root / "saved"), data)
            with self.assertRaisesRegex(ValueError, "changed"):
                s.read_pinned(src, sig, root / "empty")
