"""Control for coverage while comparing echo organization at several scales."""

import unittest
from pathlib import Path

import numpy as np

from scripts.fart_unified import structure_audit as study


class Organization(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((96, 96), "f")
        self.y[28:60, 32:64] = 27
        self.other = np.zeros_like(self.y)
        self.other[::3, ::3] = 22

    def test_correcting_clustering_at_constant_count(self) -> None:
        frame = study.frame(self.y, self.other, self.y)
        result = study.summarize(np.stack([frame, frame]), np.array([5, 200]))
        self.assertEqual(set(result), {"9", "15", "33", "63", "99"})
        for item in result.values():
            self.assertEqual(item["gap"][0][1], 0)
            self.assertLess(item["absolute_gap_change"][0], 0)
            self.assertEqual(item["draws"], 8000)

    def test_no_change(self) -> None:
        rows = np.stack([study.frame(self.y, self.y, self.y)])
        for item in study.summarize(rows, np.array([455000])).values():
            self.assertEqual(item["absolute_gap_change"], [0, 0, 0])
            np.testing.assert_array_equal(item["gap"], 0)

    def test_unmeasured_does_not_contribute(self) -> None:
        self.y[:, 38:] = np.nan
        ref = study.frame(self.y, self.other, self.other)
        self.other[:, 38:] = 44
        np.testing.assert_array_equal(ref, study.frame(self.y, self.other, self.other))

    def test_requires_common_wet_bins_and_a_development_inventory(self) -> None:
        rows = np.stack([study.frame(self.y, self.other, np.zeros_like(self.y))])
        with self.assertRaises(ValueError):
            study.summarize(rows, np.array([2202]))
        with self.assertRaisesRegex(ValueError, "Development dates only"):
            study.audit(Path("/unused"), "reserve", "0" * 64)
