"""Chronology, sensor blindness and physical bounds for microwave calibration."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from scripts.fart_moisture import humidity_fit as f
from scripts.fart_moisture import humidity_verify as v


def mock_air() -> SimpleNamespace:
    a = np.zeros((2, 1, 3, 8, 5), "f")
    a[..., 4] = np.arange(1, 9) * 1000.0
    a[..., 0] = -10
    a[..., 1] = -23
    ground = np.zeros((2, 1, 3, 6), "f")
    ground[..., 0] = 925
    ground[:, :, 1, 0] = 480
    return SimpleNamespace(
        original=a.copy(),
        projection=a,
        ground=ground,
        t=np.array([493000, 493001]),
        lead=np.array([[8], [7]]),
        ids=np.arange(3),
        positions=np.zeros((3, 3)),
        weights=csr_matrix(np.eye(3)),
    )


class Moisture(unittest.TestCase):
    def test_separate_calendars_and_lock(self) -> None:
        v.plan.distinct()
        self.assertEqual(v.sha(v.DECISION), v.PIN)
        import json

        decision = json.loads(v.DECISION.read_bytes())
        self.assertTrue(all(vv == decision[k] for k, vv in v.plan.spec().items()))

    def test_channel_blindness(self) -> None:
        a = mock_air()
        measurements = np.ones((2, 3, 20), "f")
        measurements[..., 6:] = 245.0
        d = f.predictors(a.original[:, 0], a.positions, a.t, a.lead[:, 0], measurements)
        swapped = measurements.copy()
        swapped[..., 6:] += 4
        second = f.predictors(a.original[:, 0], a.positions, a.t, a.lead[:, 0], swapped)
        for nonlinear in (True, False):
            for channels in (True, False):
                x, ok = f.design(d, channels, nonlinear)
                y, hit = f.design(second, channels, nonlinear)
                np.testing.assert_array_equal(ok, hit)
                self.assertEqual(np.array_equal(x, y), not channels)
        with self.assertRaises(ValueError):
            f.Recipe().fit(d, True)
        with self.assertRaises(ValueError):
            f.predictors(
                a.original[:, 0], a.positions, a.t, np.array([0, 1]), measurements
            )

    def test_exact_no_op_terrain_and_projected_supersaturation(self) -> None:
        a = mock_air()
        a.projection[:, :, 0, f.K, 1] = -9.97
        a.projection[:, :, 2, f.K, 1] = -11.0
        a.projection.flags.writeable = False
        x = np.zeros((2, 3, 2), "f")
        r = f.recipes()["wide"]
        _, dew = r.project(a, x)
        for j in range(3):
            np.testing.assert_array_equal(dew[..., j], a.projection[:, 0, :, f.K, 1])
        x[..., 1] = 5
        corrected, dew = r.project(a, x)
        np.testing.assert_array_equal(dew[:, 1, 2], dew[:, 1, 0])
        np.testing.assert_array_equal(dew[:, 0, 2], [-10.0, -10.0])
        np.testing.assert_array_equal(dew[:, 2, 2], [-10.0, -10.0])
        self.assertTrue(np.all(corrected <= 100))
        with self.assertRaises(ValueError):
            r.project(a, x * 2)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            r.project(a, x)

    def test_paired_by_day_keeps_shared_coverage(self) -> None:
        e = np.broadcast_to(np.array([7.0, 5.0, 3.0]), (4, 6, 3)).copy()
        e[0, 0] = np.nan
        d = np.array([1, 1, 2, 2])
        mask = np.isfinite(e[..., 0])
        r = v.paired(e, mask, d)
        self.assertEqual(r["days"], 2)
        self.assertEqual(r["n"], 23)
        self.assertEqual(r["gain"], [4.0, 2.0])
        self.assertEqual(r["interval975"], [[4.0, 4.0], [2.0, 2.0]])
        with self.assertRaises(ValueError):
            v.paired(e, ~mask, d)
