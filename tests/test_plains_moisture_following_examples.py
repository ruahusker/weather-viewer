"""The illustrations show fixed ranks, with no manual substitutions."""

import unittest

import numpy as np

from scripts.fart_moisture import following_examples as examples


class SelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        n = 15
        s = np.zeros((n, 5, 4, 17))
        s[:, :, 1, 2] = 100
        s[:, :, 1, 5] = 20
        s[:, 0, 1, 4] = 5
        s[:, -1, 1, 4] = np.arange(n)[::-1]
        size = np.full((n, 6), 112)
        # The first four rows are dropped for different reasons.
        size[0, 0] = 111
        s[1, 0, 1, 2] = 99
        s[2, -1, 1, 2] = 99
        h = np.full(n, 36)
        h[3] = 13
        self.x = {"scores": s, "size": size, "lead": h, "offset": np.zeros(n)}

    def test_use_candidate_minus_reference_and_eligible_cases(self) -> None:
        a, q, n = examples.select(self.x)
        self.assertEqual(n, 11)
        np.testing.assert_array_equal(a, [13, 9, 5])
        np.testing.assert_allclose(q, [[0.25, 0.05], [0.25, 0.25], [0.25, 0.45]])

    def test_stable_ties(self) -> None:
        self.x["scores"][:, -1, 1, 4] = 0
        self.x["scores"][4, 0, 1, 5] = 0
        a, _, n = examples.select(self.x)
        self.assertEqual(n, 10)
        np.testing.assert_array_equal(a, [6, 9, 13])

    def test_insufficient_data(self) -> None:
        self.x["scores"][:, 0, 1, 2] = 60
        with self.assertRaises(ValueError):
            examples.select(self.x)
