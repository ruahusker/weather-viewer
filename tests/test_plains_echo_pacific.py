"""The offline Pacific extension cannot change upstream samples in the interior."""

import unittest

import numpy as np

from pipeline.plains import echo_pacific as pacific


class PacificEchoTests(unittest.TestCase):
    def test_strip_matches_native_grid(self) -> None:
        self.assertEqual(pacific.EXTRA % 4, 0)
        x, y = pacific.strip_coordinates()
        self.assertEqual(x.shape, (pacific.HEIGHT, pacific.EXTRA))
        east, north = pacific.grid.transform().transform(x[100, -1], y[100, -1])
        self.assertAlmostEqual(
            east, pacific.grid.LEFT - (pacific.PAD + 0.5) * pacific.grid.SPACING, places=4,
        )
        self.assertAlmostEqual(
            north, pacific.grid.TOP - (100 - pacific.PAD + 0.5) * pacific.grid.SPACING, places=4,
        )

    def test_unchanged_interior_and_missing_inputs(self) -> None:
        tile = np.zeros((pacific.HEIGHT, pacific.EXTRA + pacific.OVERLAP, 16), "f")
        old = np.zeros((8, 16), "f")
        old[1] = 0.25
        old[2] = 1
        pts = np.array([
            [-3, 80], [1, 80], [2, 80], [36, 80], [-999, 80],
            [-3, -200], [-3, 2800], [10, 110],
        ], "f")
        np.testing.assert_array_equal(pacific.sample(old, pts, tile), old)
        tile[80, :, :] = 1
        tile[80, pacific.EXTRA - 3, 0] = -2
        result = pacific.sample(old, pts, tile)
        np.testing.assert_array_equal(result[1:3], 1)
        self.assertEqual(result[0, 0], -2)
        self.assertEqual(result[0, -1], 1)
        np.testing.assert_array_equal(result[3:], old[3:])
        self.assertEqual(old[0, 0], 0)
        self.assertEqual(old[1, -1], 0.25)

    def test_support_never_doubled_and_continuous_taper(self) -> None:
        tile = np.zeros((pacific.HEIGHT, pacific.EXTRA + pacific.OVERLAP, 16), "f")
        tile[50, :, :] = 0.75
        pts = np.array([[30, 50], [33, 50], [36, 50]], "f")
        old = np.full((3, 16), 0.5, "f")
        values = pacific.sample(old, pts, tile)
        np.testing.assert_allclose(values[:, -1], [0.875, 0.6875, 0.5])
        with self.assertRaises(ValueError):
            pacific.sample(old, pts[:1], tile)
        with self.assertRaises(ValueError):
            pacific.Pacific(tile, old)
