"""Paired coverage, onset and persistence tests for direct national runs."""

from unittest import TestCase

import numpy as np

from scripts.fart_astra import direct


class Persistence(TestCase):
    def test_all_transitions_and_missing_values(self) -> None:
        first = np.array([[19, 18, 20, 20, np.nan, 25]])
        actual = np.array([[15, 20, 5, 20, 25, np.nan]])
        forecast = np.array([[0.0, 20, 0, 22, 22, 2]])
        c = direct.transitions(first, actual, forecast)
        self.assertEqual(c.sum(), 4)
        np.testing.assert_array_equal(c[0], np.eye(2))
        np.testing.assert_array_equal(c[1], np.eye(2))
        d = direct.describe(c)
        self.assertEqual(d["cleared"]["predicted"], 0)
        self.assertEqual(d["became_wet"]["predicted"], 1)
        self.assertEqual(d["stayed_clear"]["echo_fraction"], 0.0)
        self.assertEqual(d["remained_wet"]["echo_fraction"], 1.0)
        forecast[0, 4] = np.nan
        with self.assertRaises(ValueError):
            direct.transitions(first, actual, forecast)

    def test_missing_at_launch_only_excluded_in_overlap(self) -> None:
        first = np.zeros((32, 32))
        first[:4] = np.nan
        first[8:16] = 31
        y = np.zeros_like(first)
        y[:2] = 21
        y[12:20] = 25
        y[28:] = np.nan
        arms = {"r29a": np.nan_to_num(first), "astra": np.nan_to_num(y)}
        block = direct.block(*direct.compare(first, y, arms))
        for n in direct.PAIR:
            self.assertEqual(block["all"][n]["measured"], 28 * 32)
            self.assertEqual(block["all"][n]["observed"], 10 * 32)
        for n in direct.NAMES:
            self.assertEqual(block["overlap"][n]["measured"], 24 * 32)
            self.assertEqual(block["overlap"][n]["observed"], 8 * 32)
        self.assertEqual(block["overlap"]["astra"]["fss33"], 1.0)
        self.assertEqual(block["overlap"]["hold"], block["overlap"]["r29a"])
        self.assertEqual(block["overlap"]["hold"]["pod"], 0.5)
        self.assertEqual(block["transitions"]["hold"]["cleared"]["echo_fraction"], 1)
        self.assertTrue(block["change"]["within_limits"])

    def test_absent_transition_is_undefined(self) -> None:
        y = np.zeros((15, 15))
        first = np.full_like(y, np.nan)
        pair = {"r29a": y, "astra": y}
        a = direct.block(*direct.compare(first, y, pair))
        self.assertEqual(a["all"]["r29a"]["measured"], 225)
        self.assertIsNone(a["overlap"]["astra"]["fss33"])
        self.assertIsNone(a["transitions"]["hold"]["remained_wet"]["echo_fraction"])
        self.assertFalse(a["change"]["within_limits"])

    def test_bands_neither_skip_nor_repeat_any_hour(self) -> None:
        hours = [h for i, j in direct.BANDS for h in range(i, j + 1)]
        self.assertEqual(hours, list(range(1, 61)))
