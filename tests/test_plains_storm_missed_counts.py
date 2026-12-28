"""Misses counted once by site and valid time in the comparison workspace."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_scorecard import misses


class FixedCount(unittest.TestCase):
    def test_identifies_empty_locations_and_too_few_forecasts(self) -> None:
        pairs = np.array(
            [[8, 0, 0], [6, 3, 1], [3, 7, 1], [1, 1, 1], [0, 4, 0], [0, 0, 0]]
        )
        row = misses.partition(pairs)
        self.assertEqual(row["empty_wet_site_hours"], 1)
        self.assertEqual(row["wet_site_hours"], 4)
        self.assertEqual(row["empty"], 8)
        self.assertEqual(row["short"], 3)
        self.assertEqual(row["unpaired"], 4)
        self.assertEqual(row["surplus"], 8)
        self.assertEqual(row["limit"], 7)
        self.assertEqual(row["miss"], 15)
        self.assertEqual(row["false"], 12)
        self.assertEqual(row["observed"] - row["miss"], row["hit"])

    def test_detects_invalid_clocks(self) -> None:
        for vals in (
            np.empty((0, 3)),
            np.array([[0, 0, 1]]),
            np.array([[1, 2, 0.5]]),
            np.array([[0, np.nan, 0]]),
            np.array([[-1, 1, 0]]),
        ):
            with self.assertRaises(ValueError):
                misses.partition(vals)

    def test_do_not_move_cores_between_times(self) -> None:
        row = misses.partition(np.array([[1, 0, 0], [0, 1, 0]]))
        self.assertEqual(row["limit"], 0)
        self.assertEqual(row["unpaired"], 0)
        self.assertEqual(row["empty"], 1)
        self.assertEqual(row["surplus"], 1)
