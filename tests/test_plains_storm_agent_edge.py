"""Boundaries of radar coverage must not create detached precipitation."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.fart_agent import continental, edge_field, edge_issue


class RainExtension(unittest.TestCase):
    def test_disconnected_arc_is_not_a_source(self) -> None:
        a = np.full((100, 180), np.nan, "f")
        a[:, 60:100] = 0
        a[:, 78:100] = 15
        previous = continental.extend(a)
        new, info = edge_field.extend(a)
        self.assertGreater(previous[:, :60].max(), 0.01)
        self.assertLess(new[:, :60].max(), 1e-6)
        self.assertTrue((new[:, 100:110] > 0).any())
        self.assertLess(info["residual"], 0.001)
        known = np.isfinite(a)
        np.testing.assert_array_equal(new[known], a[known])
        trial = edge_field.support(a, new)
        self.assertEqual(trial["20"]["detached"], 0)
        self.assertGreater(edge_field.support(a, previous)["20"]["detached"], 0)

    def test_masked_system_matches_independent_direct_solve(self) -> None:
        rng = np.random.default_rng(99)
        rate = rng.uniform(0, 30, size=(17, 19)).astype("f")
        rate[rng.random(rate.shape) < 0.78] = np.nan
        truth = np.nan_to_num(rate).ravel().astype("d")
        h, w = rate.shape
        a = np.eye(rate.size)
        for j, i in np.argwhere(~np.isfinite(rate)):
            for y, x in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if 0 <= y < h and 0 <= x < w:
                    a[j * w + i, y * w + x] = -1 / (4 + 1 / 35**2)
        expected = np.linalg.solve(a, truth)
        new, _ = edge_field.extend(rate)
        np.testing.assert_allclose(new.ravel(), expected, atol=5e-5, rtol=5e-6)
        self.assertLessEqual(new.max(), np.nanmax(rate))
        self.assertGreaterEqual(new.min(), 0)

    def test_no_source_or_incomplete_observations(self) -> None:
        z = np.zeros((10, 11), "f")
        z[3:] = np.nan
        self.assertEqual(edge_field.extend(z)[0].sum(), 0)
        for x in (
            np.full_like(z, np.nan),
            z - 1,
            z.astype("d"),
            z[0],
            np.full_like(z, np.inf),
        ):
            with self.assertRaises(ValueError):
                edge_field.extend(x)
        with TemporaryDirectory() as temp, self.assertRaises(FileNotFoundError):
            edge_issue.original(Path(temp))


if __name__ == "__main__":
    unittest.main()
