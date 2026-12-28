"""Grid registration and duplicate counting in the national cost check."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_agent import cost, footprint
from scripts.fart_agent import files as f


class DomainTests(unittest.TestCase):
    def test_full_extent(self) -> None:
        for length, count in ((192, 1), (193, 2), (1077, 6), (1805, 10)):
            starts = footprint.starts(length)
            self.assertEqual(len(starts), count)
            self.assertTrue(np.all(np.diff(starts) > 0))
            coverage = np.zeros(length, bool)
            for x in starts:
                coverage[x : x + f.N] = True
            self.assertTrue(coverage.all())
            self.assertEqual(starts[-1] + f.N, length)
        with self.assertRaises(ValueError):
            footprint.starts(191)

    def test_only_extend_terrain(self) -> None:
        mask = np.array([[True, False], [True, True]])
        z = np.array([[1.0, np.nan], [2, 3]])
        a = footprint.fill_elevation(z, mask)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a[0, 0], 1)
        self.assertEqual(a[-1, -1], 3)
        self.assertTrue(np.isnan(z[0, 1]))
        with self.assertRaises(ValueError):
            footprint.fill_elevation(z, ~mask)
        with self.assertRaises(ValueError):
            footprint.fill_elevation(z, np.zeros_like(mask))

    def test_coordinates_move_together(self) -> None:
        a = np.array([[21.25, 17.0, 125, 0, 1]], dtype="f")
        data = {k: a for k in footprint.OBS}
        d = f.SIZE + 16
        image = np.arange(d**2, dtype="f").reshape(d, d)
        data.update(
            active=np.ones((208, 208), bool),
            terrain=image,
            radar=np.broadcast_to(image, (3, 2, d, d)),
        )
        first = footprint.shift(data, 0, 0)
        second = footprint.shift(data, 7, 13)
        self.assertEqual(first["terrain"][7, 13], second["radar"][0, 1, 0, 0])
        np.testing.assert_array_equal(
            first["station"] - second["station"], [[13, 7, 0, 0, 0]]
        )
        np.testing.assert_array_equal(second["station"], second["sounding"])
        self.assertEqual(a[0, 0], 21.25)
        with self.assertRaises(ValueError):
            footprint.shift(data, 20, 10)


class DuplicateChecks(unittest.TestCase):
    @staticmethod
    def tile(row: int, col: int, z: float, support: float, total: float) -> tuple:
        a = np.zeros((3, 4, f.N, f.N), dtype="f")
        a[0] = z
        a[1] = total
        a[2] = support
        return {"row": row, "col": col}, a

    def test_one_duplicate_per_cell_not_per_pair(self) -> None:
        a = self.tile(0, 0, 19.9, 0.7, 0.0)
        b = self.tile(0, 1, 20, 0.9, 1.0)
        c = self.tile(0, 2, 35, 0.4, 1.5)
        region = np.ones((f.N, f.N + 2), bool)
        region[0, 22] = False
        r = cost.repeated(region, [a, b, c], 4)
        self.assertEqual(r["active"], f.N * (f.N + 2) - 1)
        self.assertEqual(r["produced"], r["active"])
        self.assertEqual(r["common"]["count"], f.N**2 - 1)
        self.assertEqual(r["both_supported"]["count"], f.N)
        self.assertEqual(r["both_supported"]["20"]["different"], f.N)
        self.assertEqual(r["common"]["20"]["different"], f.N * (f.N - 1) - 1)
        self.assertEqual(r["common"]["at_least_1mm_apart"], f.N * (f.N - 1) - 1)
        self.assertEqual(r["common"]["35"]["different"], f.N * (f.N - 1) - 1)
        with self.assertRaises(ValueError):
            cost.repeated(region, [a, b, c, c], 4)
        with self.assertRaises(ValueError):
            cost.repeated(region, [a, b], 4)

    def test_failed_and_unsampled_windows_are_not_dry(self) -> None:
        a = self.tile(0, 0, 20, 0.7, 2)
        b = ({"row": 0, "col": 10}, None)
        m = np.ones((f.N, f.N + 10), bool)
        r = cost.repeated(m, [a, b], 1)
        self.assertEqual(r["produced"], f.N**2)
        self.assertEqual(r["common"]["count"], 0)
        self.assertEqual(r["planned_overlap"], f.N * (f.N - 10))
        with self.assertRaises(ValueError):
            cost.repeated(m, [a, b], 5)
        with self.assertRaises(ValueError):
            cost.repeated(m[:, 1:], [a, b], 4)
