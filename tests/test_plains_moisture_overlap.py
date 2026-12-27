"""Controls for echo placement and motion on matched prior forecasts."""

import unittest

import numpy as np

from scripts.fart_moisture import sequence_common as common
from scripts.fart_moisture import sequence_report as report


class Transitions(unittest.TestCase):
    def test_transitions_need_shared_prior_hits_or_common_dry(self) -> None:
        before = np.array([[30.0, 24.0, 0.0, 0.0, 30.0, np.nan, 30.0]])
        after = np.array([[0.0, 30.0, 24.0, 0.0, 30.0, 20.0, np.nan]])
        prior = np.array(
            [
                [[28.0, 26.0, 2.0, 0.0, 28.0, 30.0, 28.0]],
                [[31.0, 25.0, 0.0, 0.0, 0.0, 23.0, 21.0]],
            ]
        )
        new = np.array(
            [
                [[0.0, 0.0, 0.0, 0.0, 28.0, 23.0, 32.0]],
                [[23.0, 25.0, 27.0, 0.0, 28.0, 20.0, 27.0]],
            ]
        )
        val = common.compare(prior, new, before, after, 20.0)
        np.testing.assert_array_equal(
            val, [[[1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 0]]]
        )
        new[1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            common.compare(prior, new, before, after, 20.0)

    def test_block_weighted_pairs(self) -> None:
        x = np.zeros(
            (5, len(common.POINTS) - 1, len(common.TARGETS), len(common.LABELS), 3), int
        )
        x[..., 0] = 10
        x[..., 1] = 3
        x[..., 2] = 4
        out = common.summarize(x, np.arange(5) * 168)
        r = out["r27e"]["20"]["cleared"]
        self.assertEqual(r["cells"], 50)
        np.testing.assert_allclose(r["delta_wet"], [0.1, 0.1, 0.1])
        self.assertIsNone(report.score(np.array([np.nan] * 4001))[1])

    def test_equal_area_support(self) -> None:
        data = {
            "placed": np.array(
                [[[[2.0, 1, 2, 5, 4, 10, 12], [0.0, 0, 0, 0, 0, 0, 0]]]] * 2
            ),
            "against": np.array(["r27e"]),
        }
        d = report.placement(data, np.ones(2, bool), np.arange(2) * 24)["r27e"]
        self.assertEqual(d["20"]["common"], 4)
        self.assertAlmostEqual(d["20"]["delta_fss33"][0], 4 / 12 - 5 / 10)
        self.assertAlmostEqual(d["20"]["delta_precision"][0], 0.5)
        self.assertEqual(d["35"]["delta_precision"], [None] * 3)


if __name__ == "__main__":
    unittest.main()
