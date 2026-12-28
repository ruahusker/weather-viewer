"""Require fixed coverage, timing, identity and single-count station evidence."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import blind_stations as b


class SurfaceCheck(unittest.TestCase):
    def test_require_decision_before_data(self) -> None:
        with (
            patch.object(b, "Surface", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            b.run(Path("."), "a" * 64)

    def test_exact_wet_subset(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            p = root / "sensitivity90/observations"
            p.mkdir(parents=True)
            y = np.full((128, 128), np.nan, "f")
            y[1, :3] = [33, 37, 16]
            key = "ABC-491218"
            path = p / (key + ".npz")
            np.savez(
                path,
                original=hashlib.sha256(y.tobytes()).hexdigest(),
                method="proof",
                key=key,
                bits=np.packbits([0, 1]),
            )
            proof = {"method": "proof", "files": {key: b.digest(path)}}
            result = b.read_screen(root, proof, key, y)
            np.testing.assert_array_equal(result[1, :3], [0.0, 20.0, 0.0])
            np.testing.assert_array_equal(np.isnan(y), np.isnan(result))
            y[1, 0] = 32
            with self.assertRaises(ValueError):
                b.read_screen(root, proof, key, y)

    def test_same_station_hour_uses_nearest_antenna(self) -> None:
        class Fake:
            def reports(self, t: int, center: tuple) -> tuple:
                return (
                    [201],
                    [center[0]],
                    [64],
                    np.ones((1, len(b.ground.MEASURES)), bool),
                )

        y = np.zeros((3, 128, 128), "f")
        row = SimpleNamespace(
            h=[36, 36, 13], s=["B", "A", "A"], t=490999, b=y.copy(), m=y.copy()
        )
        info = {"centers": {"A": [62, 64], "B": [57, 64]}}
        y[1, 62, 64] = row.m[1, 62, 64] = 20
        y[1, 64, 64] = np.nan
        use, duplicates = b.nearest(row, y, info, Fake())
        self.assertEqual((len(use), duplicates), (1, 1))
        self.assertEqual(use[(201, 491035)][1], 1)
        result = b.tables(*b.tally(row, np.ones_like(y, bool), y, use))
        self.assertEqual(result["1"]["new_dry_hit"]["count"], 1)
        self.assertEqual(result["5"]["all"]["count"], 0)
        self.assertEqual(result["11"]["all"]["count"], 0)
        y[1, 62, 64] = np.nan
        use, duplicates = b.nearest(row, y, info, Fake())
        self.assertEqual(use[(201, 491035)][1], 0)

    def test_two_hours_and_both_gauges_required(self) -> None:
        g = b.Surface.__new__(b.Surface)
        g.data = np.zeros((6, 3, len(b.observations.SURFACE)), "f")
        g.index = np.array([[0, 130, 150], [1, 129, 150], [2, 130, 149]])
        g.start = 1000
        g.usable = np.ones((6, 3), bool)
        g.usable[4, 1] = False
        g.data[3, 2, b.observations.SURFACE.index("inch")] = np.nan
        g.data[4, 0, b.observations.SURFACE.index("wet")] = 1.0
        i, r, c, z = g.reports(1003, (130, 150))
        self.assertEqual(i.tolist(), [0])
        self.assertEqual((r[0], c[0]), (64, 64))
        self.assertTrue(z[0, b.ground.MEASURES.index("wet_following")])
        self.assertFalse(z[0, b.ground.MEASURES.index("wet_previous")])
        with self.assertRaises(ValueError):
            g.reports(1005, (130, 150))
