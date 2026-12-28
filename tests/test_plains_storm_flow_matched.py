"""Verification controls for area and initially correct radar positions."""

import unittest

import numpy as np

from scripts.fart_unified import flow_alignment as flow
from scripts.fart_unified import flow_matched as match


class TestMatchedMotion(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((128, 128, 4), "f")
        self.mask = np.ones((128, 128), bool)
        self.tracks = flow.pressure_tracks(
            np.full((32, 32, 2), [12, 0], "f"), np.ones((32, 32), bool), 1
        )

    def test_counts_ignore_missing_and_include_threshold(self) -> None:
        a = self.frame
        a[45:55, 45:55] = 20
        a[45:55, 55:65, 1:] = 26
        a[46, 46] = [np.nan, 45, 45, 45]
        a[56, 56, 1] = -1
        count, raw, matched = match.common_area(a, self.mask)
        np.testing.assert_equal(count, [99, 199, 199, 199])
        np.testing.assert_equal(raw[1], matched[1])
        self.assertFalse(matched[1][46, 46])
        self.assertEqual(matched[0][50, 49, 1], 0)
        self.assertGreater(matched[0][50, 60, 1], 0)
        self.assertEqual(matched[0][50, 60, 0], 0)
        self.assertAlmostEqual(matched[0][50, 59, 0], 10 / 121)
        self.assertEqual(a[45, 45, 1], 20)
        a[..., 2] = 0
        self.assertIsNone(match.common_area(a, self.mask)[2])

    def test_agreed_start_and_upstream_radar(self) -> None:
        self.frame[60:61, 50:54] = 21
        self.frame[60, 53, 2] = 19.99
        later = np.zeros_like(self.frame)
        later[60, 62:64] = 30
        later[60, 64, 1:] = 40
        counts = match.paired_hits(self.frame, later, self.mask, self.tracks)
        np.testing.assert_equal(counts[1, :, 0], 3)
        np.testing.assert_equal(counts[1, :, 1], [2, 3, 3, 3])
        np.testing.assert_equal(counts[1, :, 2], [2, 2, 2, 2])
        r = match.agreement(counts[None], np.array([456000]))
        self.assertEqual(r["fixed"]["continued"], 0)
        self.assertEqual(r["along"]["continued"], 2)
        self.assertEqual(r["along"]["r29a"]["retained"], 1)
        self.assertEqual(r["along"]["gentle"]["still_wet_after_clearing"], 1)
        self.assertAlmostEqual(r["along"]["mixture"]["wet_rate"]["change"], 1 / 3)
        later[60, 64, 0] = np.nan
        r = match.paired_hits(self.frame, later, self.mask, self.tracks)
        np.testing.assert_equal(r[1, :, 0], 2)

    def test_unknown_path_cannot_count_as_clear(self) -> None:
        self.frame[55:60, 40:60] = 23
        self.tracks[1] = -2
        z = match.paired_hits(self.frame, self.frame, self.mask, self.tracks)
        self.assertEqual(z.sum(), 0)
        r = match.agreement(z[None], np.array([1]))
        self.assertIsNone(r["along"]["gentle"]["retained"])
        self.assertIsNone(r["fixed"]["r29a"]["wet_rate"]["change"])
        z[1, 1, 0] = 2
        with self.assertRaises(ValueError):
            match.agreement(z[None], np.array([1]))

    def test_motion_difference_only_on_comparable_pixels(self) -> None:
        a = self.frame
        a[44:63, 50:64] = 21
        b = np.roll(a, 12, axis=1)
        b[..., 1] = a[..., 1]
        raw = flow.moments(
            flow.fractions(a, self.mask), flow.fractions(b, self.mask), self.tracks, 2
        )
        r = match.difference(raw[None], np.array([1]))
        self.assertEqual(r["excess"]["gentle"]["change"], 0)
        self.assertLess(r["excess"]["r29a"]["change"], 0)
        self.assertEqual(match.difference(raw[None][:0], np.array([])), {"windows": 0})
        raw[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            match.difference(raw[None], np.array([1]))
