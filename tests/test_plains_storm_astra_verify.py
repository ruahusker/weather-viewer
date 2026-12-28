"""Tests for fair comparison of unconstrained standalone forecasts."""

from unittest import TestCase

import numpy as np

from scripts.fart_astra import seal, verify
from scripts.fart_astra import station_compare as station


class Replays(TestCase):
    def test_atmospheric_forecast_can_change_strong_returns(self) -> None:
        y = np.zeros((128, 128), "f")
        y[48:56, 52:57] = 40
        x = np.stack((y, np.zeros_like(y), np.roll(y, 1, axis=0)))
        scores, equal, objects = verify.paired(y, x)
        self.assertEqual(scores.shape, (3, 4, 17))
        self.assertEqual(scores[0, 2, 3], 40)
        self.assertEqual(scores[1, 2, 3], 0)
        self.assertEqual(objects[1, 1], objects[0, 1])
        self.assertGreater(objects[0, 2], 0)
        self.assertEqual(objects[1, 2], 0)
        np.testing.assert_array_equal(equal[:, 1, 0], [0, 40, 0])
        y[:10] = np.nan
        x[:, :10] = np.nan
        scores, _, _ = verify.paired(y, x)
        self.assertTrue((scores[:, :, 0] == 118 * 128).all())
        x[2, 91, 10] = np.nan
        with self.assertRaises(ValueError):
            verify.paired(y, x)

    def test_missing_patches_of_radar(self) -> None:
        y = np.full((2, 128, 128), np.nan)
        y[:, 0, :4] = [[0, 0, 25, 25], [0, 25, 0, 25]]
        y[0, 1, 1] = 25
        p = np.stack((y, y[::-1], np.zeros_like(y)))
        events = verify.track(y, p)
        np.testing.assert_array_equal(events[0, :16].reshape(4, 4), np.eye(4))
        np.testing.assert_array_equal(
            events[:, 16:], [[1, 0, 1, 1], [1, 1, 1, 1], [1, 0, 1, 0]]
        )
        np.testing.assert_array_equal(events[:, :16].sum(1), [4] * 3)
        p[1, 1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            verify.track(y, p)

    def test_coverage_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "nested"):
            seal.check_counts({"counts": [[1, 0, 2, 1]] * 85})

    def test_no_accumulation_across_missing_gauges(self) -> None:
        x = np.ones((8, 6, 2))
        x[1, 5, 0] = np.nan
        obs = station.amounts(x)
        self.assertTrue(np.isnan(obs[-1, 7, 0]))
        self.assertEqual(obs[-1, 7, 1], 8)
        self.assertTrue(np.isnan(obs[6, 6, 0]))
        self.assertEqual(obs[7, 6, 0], 6)
        fc = np.tile(np.nan_to_num(obs)[None], (3, 1, 1, 1))
        out = station.counts(obs, fc)
        np.testing.assert_array_equal(out[-1, :, 7, 0], [1] * 3)
        np.testing.assert_array_equal(out[-1, :, 6, 0], [2] * 3)
        self.assertTrue((out[..., 1] == 0).all())
        fc[0, -1, -1, 1] = np.nan
        with self.assertRaises(ValueError):
            station.counts(obs, fc)


class PairedStatistics(TestCase):
    def test_difference_resampling_keeps_storm_days_together(self) -> None:
        from scripts.fart_astra import report

        x = np.ones((4, 3, 17))
        x[..., 0] = 1000
        x[..., 1:4] = [10, 12, 6]
        x[..., 4:8] = [4, 10, 5, 10]
        x[:, 1, 4] = 6
        x[:, 2, 4] = 3
        x[:, 1, 2] = 15
        y = report.group(x, report.radar_scores)
        self.assertAlmostEqual(y["values"]["r29a"]["fss33"], 0.4)
        delta = y["contrasts"]["operator_vs_auto"]
        self.assertEqual(delta["fss33"]["negative"], 4)
        np.testing.assert_allclose(delta["fss33"]["interval"], [-0.3, -0.3])
        self.assertGreater(
            y["contrasts"]["auto_vs_r29a"]["false_per_1000"]["change"], 3
        )

    def test_no_change_between_failed_calls_never_passes_as_detection(self) -> None:
        from scripts.fart_astra import report

        x = np.zeros((3, 20))
        x[:, 4] = 10
        x[:, 8] = 3
        x[:, 6] = 2
        d = report.transition_scores(x)
        np.testing.assert_array_equal(d["onset_detection"], [0] * 3)
        self.assertTrue(np.isnan(d["fixed_kept"]).all())
