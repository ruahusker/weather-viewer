"""Checks for six-hour probability constraints inside a 24-hour forecast."""

import unittest

import numpy as np

try:
    import torch  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest(
        "Use the FART training environment for PyTorch tests"
    ) from exc

from scripts.fart_moisture.rain_nested import six_hours


class SixHours(unittest.TestCase):
    def test_all_nineteen_overlapping_windows(self) -> None:
        wet = np.full((24, 3), 0.1, "f")
        wet[0, 0] = 0.85
        wet[-1, 1] = 0.87
        wet[:, 2] = 0.01
        predicted = np.full_like(wet, 0.2)
        predicted[:5, 0] = 1.0
        predicted[22, 2] = 0.8
        result = six_hours(wet, predicted)
        self.assertEqual(result.shape, (19, 3))
        np.testing.assert_allclose(result[0], [0.85, 0.2, 0.06])
        np.testing.assert_allclose(result[-1], [0.2, 0.87, 0.06])
        np.testing.assert_allclose(result[1:-1], np.tile([0.2, 0.2, 0.06], (17, 1)))
        np.testing.assert_allclose(result.max(axis=0), [0.85, 0.87, 0.06])

    def test_dry_and_unavailable_samples_are_distinct(self) -> None:
        wet = np.zeros((24, 3), "f")
        np.testing.assert_array_equal(six_hours(wet, np.ones_like(wet)), 0.0)
        with self.assertRaises(ValueError):
            six_hours(wet[1:], wet[1:])
        wet[2, 1] = np.nan
        with self.assertRaises(ValueError):
            six_hours(wet, wet)


if __name__ == "__main__":
    unittest.main()
