"""Keep the descriptive week diagnostic consistent with the accepted limits."""

import unittest

import numpy as np

from scripts.fart_lifetime import stability


class StabilityChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.score = np.array(
            [[[1100, 100, 20, 5, 10, 100], [1100, 100, 25, 7, 12, 100]]], dtype=float
        )
        self.same = np.array([[4, 5, 5, 11, 12, 100, 100]], dtype=float)
        self.counts = np.array(
            [[[200, 120, 118], [200, 100, 104], [1, 0, 0], [1, 0, 0]]], dtype=float
        )
        self.transitions = np.array(
            [[[[10, 5, 2], [10, 5, 1]], [[10, 5, 3], [10, 5, 2]]]], dtype=float
        )

    def test_false_limits_assessed_separately(self) -> None:
        step = (self.counts, self.transitions)
        ok = stability.votes(self.score, self.same, [step, step])
        self.assertTrue(ok["joint"].item())
        self.score[0, 1, 2] = 26
        bad = stability.votes(self.score, self.same, [step])
        self.assertTrue(bad["false_share"].item())
        self.assertFalse(bad["false_count"].item())
        self.assertFalse(bad["joint"].item())
        self.score[0, 1, 2:4] = [24, 5]
        self.assertFalse(
            stability.votes(self.score, self.same, [step])["false_share"].item()
        )

    def test_timing_does_not_pass_on_uniform_growth(self) -> None:
        step = (self.counts, self.transitions)
        same = self.counts.copy()
        same[:, 0, 2] = 121
        same[:, 1, 2] = 101
        self.assertFalse(
            stability.votes(self.score, self.same, [(same, self.transitions)])[
                "direction"
            ].item()
        )
        same[:, 0, 2] = 123
        bad = stability.votes(self.score, self.same, [step, (same, self.transitions)])
        self.assertTrue(bad["direction"].item())
        self.assertFalse(bad["lingering2"].item())
        self.assertFalse(bad["joint"].item())
        with self.assertRaises(ValueError):
            stability.votes(self.score, self.same, [])
