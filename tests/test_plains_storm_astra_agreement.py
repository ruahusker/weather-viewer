"""Disjoint comparisons with the identical measured mask for all methods."""

from unittest import TestCase

import numpy as np

from scripts.fart_astra import agreement as a


class Agreement(TestCase):
    def test_every_possible_joint_outcome(self) -> None:
        y, *x = a.FLAGS.astype("f") * 20
        table = a.bins(y, np.stack(x), 20)
        np.testing.assert_array_equal(table, np.ones(16))
        np.testing.assert_array_equal(a.original(table), [[16, 8, 8, 4]] * 3)
        out = a.split(np.stack([table, table]))["groups"]
        for name in ("neither", "both", "fart_only", "astra_only"):
            self.assertEqual(out[name]["values"]["cells"], 8)
            self.assertEqual(out[name]["values"]["confirmed_share"], 0.5)
        self.assertEqual(out["added_outside_fart"]["values"]["events"], 2)

    def test_missing_data_and_zero_coverage(self) -> None:
        y = np.array([np.nan, 25, 25, 0])
        x = np.array([[np.nan, 30, 0, 0], [np.nan, 0, 0, 0], [np.nan, 0, 30, 0]])
        z = a.bins(y, x, 20)
        d = a.split(z[None])["groups"]
        self.assertIsNone(d["both"]["values"]["confirmed_share"])
        self.assertEqual(d["added_outside_fart"]["values"]["events"], 1)
        self.assertEqual(d["fart_only"]["values"]["events"], 1)
        self.assertEqual(d["neither"]["values"]["clear"], 1)
        x[2, 2] = np.nan
        with self.assertRaises(ValueError):
            a.bins(y, x, 20)

    def test_counts_cannot_appear_from_excluded_cells(self) -> None:
        y = np.array([np.nan, 5, 34.9, 35])
        x = np.array([[50, 5, 34.9, 35]] * 3)
        table = a.bins(y, x, 35)
        np.testing.assert_array_equal(a.original(table), [[3, 1, 1, 1]] * 3)
        self.assertEqual(table[15], 1)
        self.assertEqual(table[0], 2)
