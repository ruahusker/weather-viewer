"""Skill components must reconstruct the original scores and literal reversals."""

import itertools
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_moisture import metrics, placement
from scripts.fart_unified import time_order as order


class NeighborhoodOrder(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((2, 80, 80), "f")
        self.y[0, 30:40, 15:25] = 20
        self.y[1, 30:40, 55:65] = 31
        self.x = np.stack([self.y[::-1], self.y], axis=1)

    def test_average_of_all_center_permutations(self) -> None:
        a = np.array([[0.2], [0.6], [0.7]])
        b = np.array([[0.1, 0.7], [0.6, 0.1], [0.4, 0.5]])
        v = order.products(a, b)
        expect = np.mean(
            [2 * (a * b[list(i)]).sum(0) for i in itertools.permutations(range(3))],
            axis=0,
        )
        np.testing.assert_allclose(v[:, 1], expect)
        self.assertGreater(v[0, 0], v[0, 1])
        self.assertLess(v[1, 0], v[1, 1])

    def test_skips_zero_common_budget_but_scores_forecasts(self) -> None:
        self.x[0, 0] = 0
        q = order.location(self.y[0], self.x[0])
        self.assertTrue(q[0, 0, 2] > 0)
        self.assertTrue(q[0, 1, 0] > 0)
        self.assertFalse(q[2].any())

    def test_full_and_equal_scores_match_original(self) -> None:
        y, x = self.y[0], self.x[0]
        y[:, 20:24] = np.nan
        x[0, :70, 40:70] = 22
        x[1, 20:35, 30:42] = 31
        expected = metrics.Match(y, x[0])
        raw = np.stack([expected.score(f)[1] for f in x])
        eq = placement.matched(expected, x)[0, 0]
        terms = order.location(y, x)
        np.testing.assert_array_equal(terms[0][:, [0, 2]], raw[:, 4:6])
        np.testing.assert_array_equal(terms[1][:, [0, 2]], raw[:, 6:8])
        np.testing.assert_array_equal(terms[2, :, 0], eq[3:5])
        np.testing.assert_array_equal(terms[2, :, 2], eq[5:7])

    def test_timing_does_not_reward_static_copies(self) -> None:
        x = self.x.copy()
        x[1] = x[0]
        v = order.ordering(self.y, x)
        self.assertFalse(v[:, :, :2].any())
        self.assertTrue(v[:, :, 2].all())

    def test_correct_direction_reversal_and_identical_amount(self) -> None:
        delta = order.ordering(self.y, self.x)
        self.assertTrue((delta[:, 0, 0] < 0).all())
        np.testing.assert_allclose(delta[:, 1, 0], -delta[:, 0, 0])
        np.testing.assert_allclose(delta[:, :, 1], 0, atol=1e-12)
        np.testing.assert_allclose(order.ordering(self.y, self.x[::-1]), delta[:, ::-1])

    def test_mean_only_change_has_zero_local_gain(self) -> None:
        y = np.zeros_like(self.y)
        y[1] = 20
        x = np.stack([y[::-1], y], axis=1)
        v = order.ordering(y, x)
        np.testing.assert_array_equal(v[:, :, 0], v[:, :, 1])
        np.testing.assert_array_equal(v[:, 1, 0], v[:, 1, 2])

    def test_different_coverage_and_pooled_denominator(self) -> None:
        self.y[0, :, :10] = np.nan
        self.y[1, 60:] = np.nan
        denom = order.ordering(self.y, self.x)
        y = self.y.copy()
        y[:, ~np.isfinite(y).all(0)] = np.nan
        same = [order.location(z, x) for z, x in zip(y, self.x, strict=True)]
        wrong = [order.location(z, x) for z, x in zip(y, self.x[::-1], strict=True)]
        np.testing.assert_allclose(denom[:, :, 2], sum(same)[:2, :, 2], rtol=1e-7)
        np.testing.assert_allclose(
            denom[:, :, 0], (sum(same) - sum(wrong))[:2, :, 0], rtol=1e-7
        )
        self.x[0, :, 60:] = 27
        np.testing.assert_array_equal(denom, order.ordering(self.y, self.x))

    def test_reject_incomplete_or_reserved_material(self) -> None:
        with self.assertRaises(ValueError):
            order.evaluate(Path("/unused"), "reserve", "0" * 64)
        with self.assertRaises(ValueError):
            order.ordering(self.y, self.x[:1])
        with self.assertRaises(ValueError):
            order.ordering(self.y, self.x * np.nan)
        self.y[0] = np.nan
        with self.assertRaises(ValueError):
            order.ordering(self.y, self.x)
        with self.assertRaises(ValueError):
            order.location(self.y[0], self.x[0])

    def test_no_valid_boxes(self) -> None:
        y = self.y.copy()
        y[:, 1:] = np.nan
        self.assertFalse(order.ordering(y, self.x).any())
        self.assertFalse(order.location(y[0], self.x[0]).any())
