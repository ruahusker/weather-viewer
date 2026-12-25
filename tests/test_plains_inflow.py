"""Parcel screening, layer selection and storm-relative helicity."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from pipeline.plains import inflow
from pipeline.plains.columns import PRESSURES
from pipeline.plains.layers import helicity
from pipeline.plains.thermo import K, lift


def sounding() -> tuple[np.ndarray, np.ndarray]:
    ground = np.array([[987, 30, 23, 4, 12, 300]], dtype=np.float32)
    levels = np.zeros((1, len(PRESSURES), 5), dtype=np.float32)
    # The 975 mb level is 500 m above ground and 850 mb is 3 km up.
    agl = np.arange(len(PRESSURES)) * 500
    levels[0, :, 4] = agl + 300
    levels[0, :, 0] = 30 - agl * 0.007
    levels[0, :, 1] = 23 - agl * 0.008
    levels[0, :, 2] = 4 + agl * 0.006
    levels[0, :, 3] = 12 + agl * 0.003 - agl**2 * 0.0000003
    levels[:, 0] = np.nan
    return ground, levels


class InflowTests(unittest.TestCase):
    def test_thresholds_and_missing(self) -> None:
        good = inflow.qualifies(
            np.array([100, 100, 99.999, np.nan, 100]),
            np.array([-249.99, -250, 0, -1, np.nan]),
        )
        np.testing.assert_array_equal(good, [True, False, False, False, False])

    def test_first_contiguous_layer_only(self) -> None:
        valid = np.array(
            [
                [1, 0, 0, 1, 1, 0],
                [0, 1, 1, 0, 1, 1],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=bool,
        )
        above = np.ones_like(valid)
        above[0, 1:3] = False
        low, high = inflow.bounds(valid, above)
        np.testing.assert_array_equal(low, [0, 1, 1, 0])
        np.testing.assert_array_equal(high, [4, 2, 1, 0])
        with self.assertRaises(ValueError):
            inflow.bounds(valid, above[:, :-1])

    def test_full_inflow_matches_standard_srh_and_subintervals_add(self) -> None:
        g, x = sounding()
        a, b, c = np.array([0]), np.array([3]), np.array([7])
        target = helicity(g, x)["srh_03km"]
        self.assertGreater(abs(target[0]), 10)
        np.testing.assert_allclose(inflow.integrate(g, x, a, c), target, atol=0.001)
        np.testing.assert_allclose(
            inflow.integrate(g, x, a, b) + inflow.integrate(g, x, b, c),
            target,
            atol=0.001,
        )
        with self.assertRaises(ValueError):
            inflow.integrate(g, x, c, a)

    def test_rejected_most_unstable_parcel_skips_lift(self) -> None:
        g, x = sounding()
        fields = {"mucape": np.array([500.0]), "mucin": np.array([-251.0])}
        with patch.object(inflow, "lift", side_effect=AssertionError):
            np.testing.assert_array_equal(inflow.effective(g, x, fields), [0])

    def test_parcel_selection_matches_each_origin_lifted_separately(self) -> None:
        g, x = sounding()
        g = np.repeat(g, 4, axis=0)
        x = np.repeat(x, 4, axis=0)
        x[1, 1:5, 1] -= 30
        x[2, 3:6, 0] += 9
        x[3, 1:, 0] -= 3
        active = np.array([False, False, True, True])
        valid = np.zeros((len(g), len(PRESSURES) + 1), bool)
        valid[:, 0] = active
        above = np.column_stack((np.ones(len(g), bool), PRESSURES < g[:, :1]))
        for j, p in enumerate(PRESSURES[1:], start=1):
            result = lift(
                np.full(len(g), p, dtype=np.float32),
                x[:, j, 0] + K,
                np.minimum(x[:, j, 0], x[:, j, 1]) + K,
                x[:, :, :2],
            )
            valid[:, j + 1] = inflow.qualifies(result["cape"], result["cin"])
        targets = inflow.bounds(valid, above)
        self.assertTrue(np.any(targets[1] > targets[0]))
        np.testing.assert_array_equal(inflow.sampled(g, x, active), targets)
