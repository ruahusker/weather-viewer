"""Checks for pooling the blind near-term case study without data reuse."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_moisture import tracked_report as t


class Report(unittest.TestCase):
    def test_calendar_includes_only_issued_hours(self) -> None:
        self.assertEqual(t.schedule(11), [("2026122707", "2026122711", 4)])
        x = t.schedule(23)
        self.assertEqual(len(x), 81)
        self.assertEqual(len(x), len(set(x)))
        self.assertEqual(len({s for s, _, _ in x}), 13)
        self.assertEqual(len({s for _, s, _ in x}), 13)
        self.assertEqual(sum(1 for _, _, h in x if h <= 9), 63)
        self.assertEqual(x[-1], ("2026122719", "2026122723", 4))
        with self.assertRaises(ValueError):
            t.schedule(24)

    def test_matched_transitions(self) -> None:
        a = [8, 0, 1, 100, 4, 2, 0, 0, 0, 1, 2, 3, 12, 13]
        row = t.movement(np.array(a))
        self.assertEqual(row["stale"][-2:], [None, None])
        self.assertEqual(row["lost"], [8, 4, 2, 0.5, 0.25])
        self.assertEqual(row["on"], [12, 13])
        a[4] = 10
        with self.assertRaises(ValueError):
            t.movement(np.array(a))

    def test_weight_by_total_cells(self) -> None:
        X = np.zeros((2, len(t.METHODS), 4, len(t.metrics.TOTALS)))
        X[..., 0:8] = [100, 15, 14, 8, 2, 7, 2, 7]
        X[..., 13:15] = [14, 12]
        Y = np.zeros((2, 3, len(t.ZONES), len(t.check.STEPS)), dtype=int)
        Y[:] = [8, 0, 1, 100, 4, 2, 0, 0, 0, 1, 2, 3, 12, 13]
        with (
            TemporaryDirectory() as d,
            patch.object(t, "read", return_value=(X, Y)),
            patch.object(t, "sha", return_value="test"),
        ):
            r = t.report(Path(d), 12)
        self.assertEqual(r["comparison"]["pairs"], 3)
        self.assertEqual(r["comparison"]["valid_times"], 2)
        self.assertEqual(r["later"], {})
        m = r["comparison"]["composite"]["20"]
        self.assertEqual(m["common_cells"], 300)
        self.assertEqual(m["transition"]["domestic"]["lost"][:3], [24, 12, 6])
