"""The last frame may move rain only within declared forecast populations."""

import unittest

import numpy as np

from scripts.fart_unified import supply_maps as m


class TestWindSelection(unittest.TestCase):
    def setUp(self):
        self.b = np.zeros((2, 128, 128), "f")
        self.c = self.b.copy()
        self.b[0, 0, :6] = 25
        self.c[0, 0, :8] = 25
        self.c[1, 0, :8] = [10, 22, 28, 31, 1, 35, 14, 25]
        self.mask = np.ones((128, 128), bool)
        scores = np.zeros((8, 4), "f")
        scores[:, 0] = self.c[1, 0, :8]
        scores[:, 2] = [1, 0.3, 0.5, 0.6, 0.8, 0.1, 1, 0]
        masks = np.ones((4, 8), bool)
        masks[1, 3] = False
        self.p = (np.arange(8), masks, scores)

    def test_historical_forecasts_not_observed_hits(self):
        dist = m.project(36, self.b, self.c, self.mask, self.p)
        np.testing.assert_equal(dist[0], self.c[-1])
        np.testing.assert_equal(dist[1], self.c[-1])
        np.testing.assert_equal(dist[2], self.c[-1])
        for row in dist:
            np.testing.assert_equal(np.sort(row.ravel()), np.sort(self.c[1].ravel()))
            np.testing.assert_equal(row[0, 4:6], [1, 35])
        self.assertEqual(dist[m.ARMS.index("only"), 0, 0], 28)
        self.assertEqual(dist[m.ARMS.index("wind"), 0, 3], 31)
        np.testing.assert_equal(dist[m.ARMS.index("forward"), 0, 6:8], [14, 25])
        np.testing.assert_equal(dist[m.ARMS.index("both"), 0, 6:8], [14, 25])
        np.testing.assert_equal(
            dist[m.ARMS.index("both"), 0, :6], dist[m.ARMS.index("forward"), 0, :6]
        )

    def test_no_early_or_unknown_movement(self):
        for row in m.project(35, self.b, self.c, self.mask, self.p):
            np.testing.assert_equal(row, self.c[-1])
        self.p[1][:] = False
        for row in m.project(50, self.b, self.c, self.mask, self.p):
            np.testing.assert_equal(row, self.c[-1])
        self.c[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            m.project(45, self.b, self.c, self.mask, self.p)

    def test_unknown_or_protected_intensity_and_ties(self):
        z = np.array([6, 15, 24, 30], "f")
        std = np.array([1, 0.6, 0.4, 0.3], "f")
        np.testing.assert_equal(m.arrange(z, std), z)
        np.testing.assert_equal(m.arrange(z, std, True), z[::-1])
        np.testing.assert_equal(m.arrange(z, 0 * std, True), z)
        np.testing.assert_equal(
            m.arrange(z, np.array([1, 0, 0.1, 0.2], "f")),
            np.array([15, 6, 24, 30], "f"),
        )
        for bad in (np.nan, 35, 4.99):
            with self.assertRaises(ValueError):
                m.arrange(np.array([bad]), np.array([1.0]))
