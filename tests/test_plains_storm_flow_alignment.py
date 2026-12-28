"""Motion verification must preserve valid area, wind units and time direction."""

import unittest

import numpy as np

from scripts.fart_unified import flow_alignment as align
from scripts.fart_unified import parcel, transport


class TestFlowSignature(unittest.TestCase):
    def setUp(self) -> None:
        self.a = np.zeros((128, 128, 4), "f")
        self.a[41:68, 45:57] = 20
        self.mask = np.ones((128, 128), bool)
        self.v = np.full((32, 32, 2), [12, 0], "f")
        self.ok = np.ones((32, 32), bool)
        self.old = align.fractions(self.a, self.mask)
        self.points = align.pressure_tracks(self.v, self.ok, 2)

    def test_constant_native_and_projected_winds_match(self) -> None:
        wind = np.full((3, parcel.SIZE, parcel.SIZE, 2), [10, 0], "f")
        at = np.array([118, 243])
        loc = align.native_tracks(
            wind, np.ones(wind.shape[1:3], bool), at, at // 2 * 2 + 1 - parcel.SIZE
        )
        np.testing.assert_allclose(loc[:, 64, 64], self.points[:, 64, 64], atol=1e-4)
        np.testing.assert_allclose(self.points[:, 64, 64, 0], [64, 40, 88, 52, 28])
        with self.assertRaises(ValueError):
            align.pressure_tracks(self.v, self.ok, 3)

    def test_moving_and_stationary_sources(self) -> None:
        # Keep all translated storms within the common five-way footprint.
        a = np.roll(self.a, 18, axis=1)
        first = align.fractions(a, self.mask)
        for k, shift in enumerate((24, 0, -24, 12)):
            a[..., k] = np.roll(a[..., k], shift, axis=1)
        result = align.moments(first, align.fractions(a, self.mask), self.points, 5)
        np.testing.assert_equal(align.correlation(result).argmax(0), [1, 0, 2, 3])
        np.testing.assert_allclose(
            align.correlation(result)[[1, 0, 2, 3], np.arange(4)], 1.0
        )
        r = align.compare(np.stack([result, result]), np.array([470000, 470200]))
        self.assertEqual(r["weeks"], 2)
        self.assertGreater(r["measured"]["nominal_vs"]["fixed"]["change"], 0)
        self.assertLess(r["r29a"]["nominal_vs"]["fixed"]["change"], 0)

    def test_missing_radar_and_wind(self) -> None:
        a = self.a.copy()
        a[40:80, 52:65, 0] = np.nan
        a[45, 50, 0] = np.nan
        coverage = align.fractions(a, self.mask)
        self.assertFalse(coverage[1][45, 50])
        self.assertTrue((coverage[0][62, 50] == 1).all())
        self.assertFalse(coverage[1][62, 50])
        common = align.moments(coverage, self.old, self.points, 5)
        forward = align.moments(coverage, self.old, self.points, 2)
        self.assertTrue((common[..., :2] == common[0, 0, :2]).all())
        self.assertLess(common[0, 0, 0], forward[0, 0, 0])
        missing = align.pressure_tracks(np.zeros_like(self.v), ~self.ok, 1)
        zero = align.moments(self.old, self.old, missing, 2)
        self.assertTrue((zero[..., 0] == 0).all())
        self.assertTrue(np.isnan(align.correlation(zero)).all())
        self.assertIsNone(
            align.compare(zero[None], np.array([1]))["measured"]["correlations"][
                "nominal"
            ]
        )

    def test_only_informative_variance_counts(self) -> None:
        wet = np.full_like(self.a, 52)
        a = align.fractions(wet, self.mask)
        score = align.moments(a, a, self.points, 5)
        self.assertTrue((score[..., 0] > 0).all())
        self.assertTrue(np.isnan(align.correlation(score)).all())
        score[1, 1, 0] -= 1
        with self.assertRaises(ValueError):
            align.compare(score[None], np.array([1]))

    def test_one_footprint_per_triplet(self) -> None:
        windows = np.repeat(self.mask[None], 6, axis=0)
        windows[3:, :40] = False
        np.testing.assert_array_equal(align.footprint(windows), windows[[0, 3]])
        windows[2, 1, 1] = False
        with self.assertRaises(ValueError):
            align.footprint(windows)

    def test_bad_origin_or_mask_is_rejected(self) -> None:
        self.points[0] = transport.origin() + 1
        with self.assertRaises(ValueError):
            align.moments(self.old, self.old, self.points, 5)
        a = self.a.copy()
        a[64, 64, 2] = np.nan
        with self.assertRaises(ValueError):
            align.fractions(a, self.mask)
