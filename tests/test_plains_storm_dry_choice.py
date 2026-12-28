"""Check tied forecast decisions, incomplete measurements, and paired accounting."""

import unittest

import numpy as np

from scripts.fart_windows import choose


class ChoiceTests(unittest.TestCase):
    def test_minimum_ties(self) -> None:
        y = np.array([[1, 0, 0, 1]] * 4)
        p = np.array(
            [
                [0.4, 0.2, 0.3, 0.1],
                [0.1, 0.1, 0.1, 0.4],
                [0.1, 0.1, 0.1, 0.1],
                [0.2, 0.1, 0.4, 0.8],
            ]
        )
        np.testing.assert_allclose(choose.exposure(y, p), [1, 1 / 3, 0.5, 0])
        np.testing.assert_allclose(
            choose.exposure(y[:, ::-1], p[:, ::-1]), [1, 1 / 3, 0.5, 0]
        )

    def test_unusable(self) -> None:
        v = np.zeros((1, 4))
        for bad in (np.nan, np.inf, 1.01, -0.1):
            with self.assertRaises(ValueError):
                choose.exposure(v, v + bad)
        with self.assertRaises(ValueError):
            choose.exposure(v, v[:, 1:])
        with self.assertRaises(ValueError):
            choose.exposure(v + 0.4, v)

    def test_complete_slot_and_spread(self) -> None:
        # First station has an exact 20 point gap, second has a 19 point gap.
        # A missing reading at the third excludes the full choice everywhere.
        y = np.array([[[1, 1, 0], [0, 1, 1], [0, 0, np.nan], [1, 1, 0]]])
        p = np.array(
            [[[0.30, 0.29, 0], [0.10, 0.10, 0], [0.20, 0.10, 0], [0.20, 0.27, 0.88]]]
        )
        six = np.array([[[0.4, 0.3, 0], [0.4, 0.3, 0], [0.3, 0.4, 1], [0.3, 0.4, 1]]])
        r = choose.compare(y, {"display": p, "whole": six}, np.ones((5, 1)))
        self.assertEqual(r["all"]["blocks"], 2)
        self.assertEqual(r["all"]["ties"], 1)
        self.assertEqual(r["spread20"]["blocks"], 1)
        self.assertEqual(r["spread20"]["risk"]["display"]["value"], 0)
        self.assertEqual(r["all"]["avoided"]["whole"]["value"], 0.5)
        self.assertEqual(r["all"]["risk"]["display"]["value"], 0.25)
        self.assertEqual(r["all"]["risk"]["random"]["value"], 0.625)
        self.assertEqual(r["all"]["risk"]["unavoidable"]["value"], 0)
        self.assertAlmostEqual(r["all"]["understatement"]["value"], 0.15)

    def test_all_wet_all_dry_and_no_large_gaps(self) -> None:
        y = np.array([[[1, 0]] * 4])
        r = choose.compare(y, {"display": np.zeros_like(y)}, np.ones((4, 1)))
        self.assertEqual(r["all"]["avoided"]["random"]["bounds"], [0, 0])
        self.assertEqual(r["all"]["mixed"], 0)
        self.assertEqual(r["spread20"]["risk"]["display"]["value"], None)
