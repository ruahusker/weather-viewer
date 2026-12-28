"""Independent checks for placement, first arrival and first clearing."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_agent import storm_check as s


class StormDiagnostics(unittest.TestCase):
    def test_one_prediction_cannot_claim_multiple_storms(self) -> None:
        a = np.array([[0, 0], [10, 0]])
        b = np.array([[1, 0], [21, 0]])
        row = s.assign(a, b)
        self.assertEqual(row["matches"], 2)
        self.assertEqual(row["mean_km"], 18)
        self.assertEqual(s.assign(a, b[:1])["matches"], 1)
        self.assertEqual(s.assign(a, b[:0])["misses"], 2)
        self.assertIsNone(s.assign(a[:0], b[:0])["csi"])
        # Maximize count before minimizing total distance.
        self.assertEqual(s.assign(a, np.array([[1, 0], [-9, 0]]))["matches"], 2)

    def test_clipping_and_budget(self) -> None:
        weather = np.zeros((60, 60), "f")
        weather[10:13, 10:13] = 20
        weather[13:16, 13:16] = 35
        weather[0:4, 0:3] = 20
        weather[28:32, 28:32] = 35
        weather[34:36, 34:36] = 35
        weather[29, 27] = np.nan
        a, b = s.components(weather, np.isfinite(weather), 20)
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 1)
        np.testing.assert_array_equal(b[0], [12.5, 12.5])
        pred = {k: np.nan_to_num(weather) for k in s.e.NAMES}
        pred["r29a"][:5] = 0
        out = s.objects(weather, pred, 20)
        self.assertEqual(out["all"]["actual"]["agent"]["matches"], 3)
        for row in out["all"]["equal_count"].values():
            self.assertEqual((row["observed"], row["forecast"]), (3, 2))
        for row in out["interior"]["actual"].values():
            self.assertEqual(row["matches"], 1)
        pred["physics"][:] = 0
        out = s.objects(weather, pred, 35)
        for row in out["all"]["equal_count"].values():
            self.assertEqual(row["matches"], 0)
            self.assertEqual(row["observed"], 2)

    def test_misses_and_shared_timing(self) -> None:
        obs = np.array(
            [[0, 0, 1, 1], [0, 0, 0, 0], [1, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1]], bool
        ).T
        pred = {k: obs.copy() for k in s.e.NAMES}
        pred["agent"][:, 0] = [0, 0, 0, 1]
        pred["agent"][0, 1] = True
        pred["physics"][:, 2] = False
        result = s.events(obs, pred)
        for row in result.values():
            self.assertEqual(row["cells"], 5)
            self.assertEqual(row["observed_change"], 4)
            self.assertEqual(row["observed_reversal"], 2)
            self.assertEqual(row["shared_changes"], 3)
            self.assertEqual(np.array(row["first_crossing_table"]).sum(), 5)
        self.assertEqual(result["physics"]["missed_change"], 1)
        self.assertEqual(result["agent"]["false_change"], 1)
        self.assertEqual(result["agent"]["shared_mae"], 1 / 3)
        self.assertEqual(result["agent"]["shared_bias"], 1 / 3)

    def test_complete_five_frame_footprint(self) -> None:
        initial = np.array([0, 30, 30, np.nan, 30])
        truth = np.tile(initial, (4, 1))
        truth[:, 0] = 20
        truth[2:, 1] = 19
        truth[2, 2] = np.nan
        pred = {k: np.nan_to_num(truth) for k in s.e.NAMES}
        out = s.timing(initial, truth, pred, 20)
        for k in s.e.NAMES:
            self.assertEqual(out["arrival"][k]["cells"], 1)
            self.assertEqual(out["clearing"][k]["cells"], 2)
            self.assertEqual(out["clearing"][k]["first_crossing_table"][3][3], 1)
            self.assertEqual(out["clearing"][k]["same_hour"], 1)
        empty = s.timing(initial, truth, pred, 35)
        self.assertIsNone(empty["clearing"]["agent"]["shared_mae"])
        with self.assertRaises(ValueError):
            s.timing(initial, truth[:-1], pred, 20)
