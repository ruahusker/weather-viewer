"""Offline tests of the finer-history transfer across FART calendars."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_unified import detail_bundle as b
from scripts.fart_unified import detail_transfer as verify


class TestNativeTransfer(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = np.zeros((3, 128, 128), "f")
        self.mask = np.ones((1, 128, 128), bool)
        self.site = np.array(["XXX"] * 3)
        self.h = np.arange(47, 50)
        self.issue = int(np.datetime64("2025-06-03T00", "h").astype(int))

    def pack(self, base: np.ndarray, current: np.ndarray, obs: np.ndarray) -> dict:
        return b.group(
            self.issue,
            self.h,
            self.site,
            base,
            current,
            obs,
            self.mask,
            np.array([self.issue - 600]),
        )

    def test_only_two_prior_forecasts(self) -> None:
        base = self.grid.copy()
        base[0, 0, :] = 20
        base[1, 0, :] = 10
        a = self.pack(base, self.grid, self.grid)
        base[2] = 40
        p = self.pack(base, self.grid + 25, self.grid + 21)
        for k in b.PREDICT:
            self.assertTrue(np.array_equal(a[k], p[k]))
        self.assertFalse(a["eligible"].any())
        self.assertTrue(p["eligible"].all())
        self.assertTrue((p["prior"][0, :, 0, 0] == [80, 40]).all())
        self.assertTrue((p["radar"] == 2).all())
        self.assertTrue(p["far"][0])

    def test_different_calendar(self) -> None:
        self.issue = int(np.datetime64("2025-12-31T00", "h").astype(int))
        with self.assertRaises(ValueError):
            self.pack(self.grid, self.grid, self.grid)
        with self.assertRaises(ValueError):
            b.folder(Path("."), "reserve")

    def test_missing_scan_never_treated_as_dry(self) -> None:
        self.mask[0, 0, 0] = False
        obs = self.grid.copy()
        obs[0] = np.nan
        v = self.pack(self.grid + 30, self.grid + 30, obs)
        self.assertTrue((v["prior"][:, :, 0, 0] == 255).all())
        self.assertFalse(v["eligible"][0, 0, 0])
        self.assertTrue((v["radar"][:, 0] == 0).all())
        self.assertEqual(v["radar"][0, 1, 0, 1], 1)
        v["radar"][0, 2, 0, 0] = 2
        with self.assertRaises(ValueError):
            b.validate(v, True)

    def test_same_site_and_adjacent_leads(self) -> None:
        self.site[2] = "YYY"
        with self.assertRaises(ValueError):
            self.pack(self.grid, self.grid, self.grid)
        self.site[2] = "XXX"
        self.h[0] -= 1
        with self.assertRaises(ValueError):
            self.pack(self.grid, self.grid, self.grid)

    def test_spatial_control_preserves_coarse_values_and_missing_footprint(
        self,
    ) -> None:
        x = np.random.default_rng(23).integers(0, 245, (2, 2, 128, 128), dtype="u1")
        x[0, :, 0, 0] = 255
        rot = verify.rotate(x)
        np.testing.assert_array_equal(rot[0, :, :4, :4], x[0, :, :4, :4])
        np.testing.assert_array_equal(rot[1, :, 3, 0], x[1, :, 0, 3])
        np.testing.assert_array_equal(verify.rotate(rot), x)

        def block_sum(z: np.ndarray) -> np.ndarray:
            return z.reshape(2, 2, 32, 4, 32, 4).sum((3, 5))

        np.testing.assert_array_equal(block_sum(rot), block_sum(x))
        np.testing.assert_array_equal(block_sum(rot >= 80), block_sum(x >= 80))

    def test_scoring_masks_held_out(self) -> None:
        sample = self.pack(self.grid, self.grid, self.grid)
        with self.assertRaises(ValueError):
            verify.predict({}, sample, 0, "cpu")
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "test.npz"
            sig = b.store(p, sample, b.PREDICT, "a")
            with np.load(p, allow_pickle=False) as z:
                self.assertEqual(set(z.files), {"method", *b.PREDICT})
            sample["radar"][:] = 2
            self.assertEqual(sig, b.store(p, sample, b.PREDICT, "a"))
            sample["prior"][:] = 80
            with self.assertRaises(ValueError):
                b.store(p, sample, b.PREDICT, "a")

    def test_predicted_dry_uses_no_earlier_truth(self) -> None:
        x = np.zeros((2, 128, 128), "u1")
        x[0, 0, 0] = 80
        x[1, 0, 1] = 90
        y = np.ones((3, 128, 128), "u1")
        y[2, 0, 1] = 0
        y[2, 0, 2] = 2
        p = np.full((4, 5, 128, 128), 0.25, "f")
        p[:, 3:] = 0.1
        known = np.zeros((128, 128), bool)
        known[0, :3] = True

        def count(k: str) -> int:
            r = verify.components(x, y, known, p)[0]
            return int(r[verify.SUBSETS.index(k), 0, 0])

        self.assertEqual(count("movable_clear"), 1)
        self.assertEqual(count("movable"), 2)
        self.assertEqual(count("both_clear"), 128 * 128 - 2)
        self.assertEqual(count("new2"), 128 * 128 - 2)
        y[:2] = 2
        self.assertEqual(count("new2"), 0)
        self.assertEqual(count("movable_clear"), 1)
        self.assertEqual(count("forecast_wet"), 1)

    def test_mismatched_scores_rejected(self) -> None:
        values = np.zeros((2, len(verify.SUBSETS), 4, 6), "d")
        values[0, 0, 2, 0] = 1
        with self.assertRaises(ValueError):
            verify.describe(values, np.zeros((2, 2, 4, 2)), self.h[:2])
