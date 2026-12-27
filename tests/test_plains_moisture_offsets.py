"""Forecast lags are defined relative to the issue being assessed."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import pressure_offsets as previous


class Schedule(unittest.TestCase):
    def test_repeated_forecasts_and_lag_horizon(self) -> None:
        issue = np.array([200, 206, 212, 200, 200, 200])
        lead = np.array([13, 24, 36, 48, 54, 60])
        when, which, index = previous.offsets(issue, lead)
        self.assertTrue(np.all(when[which] < issue[:, None]))
        np.testing.assert_array_equal(when[which], issue[:, None] - previous.LAGS)
        self.assertLess(len(when), which.size)
        # Populate a synthetic rainfall-independent field with its valid hour.
        valid = when[:, None] + previous.LEADS
        test = np.broadcast_to(valid[..., None, None], (*valid.shape, 6, 5)).astype("f")
        data = previous.lookup(test, which, index)
        for i, (t, h) in enumerate(zip(issue, lead, strict=True)):
            for j, lag in enumerate(previous.LAGS):
                np.testing.assert_array_equal(data[i, j, 0], t - 6)
                np.testing.assert_array_equal(data[i, j, 1], t)
                if lag + h <= 60:
                    np.testing.assert_array_equal(data[i, j, 2], t + h)
                else:
                    self.assertTrue(np.isnan(data[i, j, 2]).all())
        with self.assertRaises(ValueError):
            previous.lookup(test[:, :-1], which, index)

    def test_unknown_times_rejected(self) -> None:
        with self.assertRaises(ValueError):
            previous.offsets(np.array([42]), np.array([10]))
        with self.assertRaises(ValueError):
            previous.offsets(np.array([42.25]), np.array([48]))
        with self.assertRaises(ValueError):
            previous.offsets(np.array([42]), np.array([24, 48]))
