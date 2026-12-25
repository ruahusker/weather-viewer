"""Matched upper-air forecasts must verify at identical launches."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains.compare_columns import FlightLosses, compare


class FlightTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.reference = Path(directory.name) / "prior.npz"
        self.candidate = Path(directory.name) / "candidate.npz"
        self.issues = np.arange(24) * 168
        self.hours = np.tile(np.arange(12, 61, 12), (len(self.issues), 1))
        self.measured = np.ones((*self.hours.shape, 3))
        self.report = {"source": {}, "selection": False, "sites": ["A", "B", "C"]}

    def write(self, path: Path, error: int, exclude: int = 0) -> None:
        actual = self.measured
        fcst = actual + error
        fcst[..., exclude] = np.nan
        loss = FlightLosses()
        loss.add("850_temp_f", actual, fcst, actual)
        vector = np.stack([actual, actual], axis=-1)
        loss.add("500_vector_kt", vector, vector + error * np.array([3, 4]), vector, vector=True)
        loss.save(path, self.issues, self.hours, self.report)

    def test_pairs_keep_only_shared_measurements_and_count_losses(self) -> None:
        self.write(self.reference, 3, 0)
        self.write(self.candidate, 2, 1)
        result = compare(self.reference, self.candidate)
        row = result["groups"]["1-60"]["850_temp_f"]
        self.assertEqual(row["pairs"], 120)
        self.assertEqual((row["reference_only"], row["candidate_only"]), (120, 120))
        self.assertEqual(row["error_reduction"], 1)
        self.assertEqual(row["interval95"], [1.0, 1.0])
        wind = result["groups"]["49-60"]["500_vector_kt"]
        self.assertEqual(wind["pairs"], 72)
        self.assertEqual(wind["candidate"], 10)
        self.assertEqual(wind["error_reduction"], 5)
        self.assertEqual(result["groups"]["1-6"]["850_temp_f"]["pairs"], 0)

    def test_identical_counts_but_different_observations_fail(self) -> None:
        self.write(self.reference, 3)
        self.measured[0, 1, 2] += 1
        self.write(self.candidate, 2)
        with self.assertRaisesRegex(ValueError, "reports"):
            compare(self.reference, self.candidate)

    def test_different_flight_times_fail(self) -> None:
        self.write(self.reference, 3)
        self.issues += 12
        self.write(self.candidate, 2)
        with self.assertRaisesRegex(ValueError, "issues"):
            compare(self.reference, self.candidate)

    def test_wrong_launch_clock_and_development_rejected(self) -> None:
        self.issues += 1
        self.write(self.reference, 3)
        self.write(self.candidate, 2)
        with self.assertRaisesRegex(ValueError, "flight schedule"):
            compare(self.reference, self.candidate)
        self.report["selection"] = True
        with self.assertRaisesRegex(ValueError, "independent"):
            self.write(self.candidate, 2)

    def test_missing_launch_and_partial_vector_are_unscored(self) -> None:
        self.measured[0, 0, 2] = np.nan
        self.write(self.candidate, 1)
        self.write(self.reference, 2)
        row = compare(self.reference, self.candidate)["groups"]["1-60"]["500_vector_kt"]
        self.assertEqual(row["pairs"], 359)
        x = np.ones((1, 1, 1, 2))
        y = x.copy()
        y[..., 1] = np.nan
        loss = FlightLosses()
        loss.add("wind", x, y, x, vector=True)
        self.assertTrue(np.isnan(loss.errors["wind"]).all())
