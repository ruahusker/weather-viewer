"""Checks for timing cases, two-hour reappearance and unmeasured middle scans."""

import unittest

import numpy as np

from scripts.fart_unified import timing_examples as example
from scripts.fart_unified import timing_paths as paths


def sequence(values: list[str]) -> np.ndarray:
    code = {"0": 19.99, "1": 20.0, "?": np.nan}
    return np.array([[code[k] for k in v] for v in values], "f").T[:, None, :]


class History(unittest.TestCase):
    def test_exact_patterns(self) -> None:
        labels = [
            (u, v, w) for u in paths.LABELS for v in paths.LABELS for w in paths.LABELS
        ]
        totals, missing = paths.paths(
            *(sequence(list(row)) for row in zip(*labels, strict=True))
        )
        self.assertTrue((totals == 1).all())
        self.assertFalse(missing.any())

    def test_interrupted_and_unseen(self) -> None:
        obs = sequence(["110", "100", "1?0", "1?1", "111", "101", "?10", "11?"])
        live = sequence(["100", "111", "111", "101", "111", "100", "100", "110"])
        test = sequence(["101", "110", "110", "100", "101", "101", "111", "111"])
        tables, lost = paths.paths(obs, live, test)
        self.assertEqual(tables.sum(), 4)
        self.assertEqual(lost.sum(), 2)
        self.assertEqual(lost[:, 1, 0].tolist(), [1, 1])
        card = {
            "two_hour20": {
                "stale": {"eligible": 3, "change": -1 / 3},
                "retained": {"eligible": 3, "change": 0.0},
            }
        }
        report = paths.summary(tables, lost, card)
        a = report["stale"]["full_radar"]
        self.assertEqual(a["candidate"]["gap_then_wet"], 1)
        self.assertEqual(a["candidate"]["gap_not_observed"], 1)
        self.assertEqual(a["gained_by_reentry"], 1)
        self.assertEqual(a["lost_continuing"], 1)
        self.assertEqual(
            report["retained"]["full_radar"]["candidate"]["gap_also_observed"], 1
        )
        card["two_hour20"]["retained"]["eligible"] = 8
        with self.assertRaises(ValueError):
            paths.summary(tables, lost, card)

    def test_unavailable_forecast(self) -> None:
        a = sequence(["100", "001"])
        with self.assertRaises(ValueError):
            paths.paths(a, a, sequence(["100", "?10"]))
        with self.assertRaises(ValueError):
            paths.paths(a[:2], a[:2], a[:2])

    def test_common_support(self) -> None:
        obs = np.ones((3, 128, 128), "f") * 21
        obs[-1] = 6
        live = obs.copy()
        candidate = obs.copy()
        candidate[-1, 3:7, 115:] = 20
        obs[2, 4, 122] = np.nan
        live[0, 5, 115] = 9
        live[2, 5, 116] = 20
        candidate[0, 5, 117] = 17
        gone, extra = example.picked(obs, live, candidate)
        self.assertEqual(int(extra.sum()), 48)
        self.assertEqual(int(gone.sum()), 128 * 128 - 3)
        row, col = example.focus(extra)
        self.assertEqual((row.stop - row.start, col.stop - col.start), (48, 48))
        self.assertEqual(extra[row, col].sum(), extra.sum())
        self.assertEqual(
            example.describe(obs, live, live, candidate)["states"]["observed"][
                "active"
            ][-1],
            0,
        )
        with self.assertRaises(ValueError):
            example.picked(obs, live, live)
        extra[127, 0] = True
        self.assertEqual(extra[example.focus(extra)].sum(), extra.sum())
