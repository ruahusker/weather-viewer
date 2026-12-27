"""Tests for the late composite reflectivity decision on matched radar cells."""

import copy
import json
import unittest

import numpy as np

from scripts.fart_moisture import late_decision as card
from scripts.fart_moisture import late_replay as replay


class LateDecisionTest(unittest.TestCase):
    def test_fair_comparison_with_missing_measurements(self) -> None:
        radar = np.zeros((2, 64, 64), "f")
        radar[:, 12:26, 8:19] = 25
        radar[:, :, 52:] = np.nan
        a = np.nan_to_num(radar[0])
        x = np.stack([a, a])
        y = x.copy()
        y[1, :, 53:] = 25
        s = replay.compare(x, y, radar)
        np.testing.assert_array_equal(s["scores"][0], s["scores"][1])
        self.assertEqual(s["scores"][0, 1, 0], 52 * 64)
        self.assertEqual(s["matched"][0], 14 * 11)
        radar[0] = np.nan
        with self.assertRaises(ValueError):
            replay.compare(x, y, radar)

    def test_false_alarm_ratio_can_fall_while_false_count_rises(self) -> None:
        a = np.zeros((2, 2, len(card.metrics.TOTALS)))
        a[:, 0, :4] = [1100, 100, 20, 5]
        a[:, 1, :4] = [1100, 100, 40, 20]
        m = card.measures(a)
        self.assertLess(m["far"]["change"], 0)
        self.assertEqual(m["false_per_1000"]["change"], 5)
        self.assertEqual(m["counts"]["miss"], [95, 80])
        a[0, 0, 0] -= 1
        with self.assertRaises(ValueError):
            card.measures(a)

    def test_clear_and_continue_are_separate(self) -> None:
        a = np.zeros((2, 64, 64), "f")
        a[:, 20:40, 20:40] = 24
        a[1, 20:30, 20:40] = 0
        first = np.stack([a[0], a[0]])
        last = np.stack([a[1], a[0]])
        result = replay.compare(first, last, a)
        m = card.rates(
            np.stack([result["transition"]] * 2), np.stack([result["common"]] * 2)
        )
        self.assertEqual(m["stale"]["change"], 1)
        self.assertEqual(m["stale"]["eligible"], 200)
        self.assertEqual(m["retained"]["change"], 0)
        self.assertEqual(m["exit_csi"]["reference"], 1)
        self.assertEqual(m["exit_csi"]["candidate"], 0)
        self.assertIsNone(m["onset_csi"]["reference"])

    def test_equal_area_does_not_reward_extra_fill(self) -> None:
        a = np.zeros((2, 64, 64), "f")
        a[:, 10:25, 10:25] = 22
        maps = a.copy()
        maps[:, 10:17, 10:25] = 28
        maps[0, 17:25, 10:25] = 0
        s = replay.compare(maps, maps, a)
        x = card.placement.compute(s["matched"])
        self.assertAlmostEqual(x[0], x[1])
        f = card.metrics.scores(s["scores"])
        self.assertGreater(f[1, 1, 0], f[0, 1, 0])

    def test_weekly_blocks_and_empty_returns(self) -> None:
        a = np.zeros((2, 64, 64), "f")
        a[:, 12:23, 6:15] = 24
        x = replay.compare(a, a, a)
        rows = {k: np.stack([v] * 4) for k, v in x.items()}
        rows.update(
            site=np.array(["A", "B", "A", "B"]),
            valid=np.array([10, 10, 201, 201]),
            lead=np.array([36, 48, 36, 48]),
        )
        score = card.summarize(rows, np.ones(4, dtype=bool), 100)
        self.assertEqual(score["weeks"], 2)
        self.assertEqual(score["thresholds"]["20"]["fss33"]["interval"], [0, 0])
        self.assertIsNone(score["thresholds"]["45"]["fss33"]["change"])
        self.assertEqual(card.screen(score, score, 1)["decision"], "hold")
        json.dumps(score, allow_nan=False)

    def test_automatic_result_cannot_deploy(self) -> None:
        values = {
            "thresholds": {
                "20": {
                    "fss33": {"change": 0.02, "interval": [-0.003, 0.04]},
                    "detection": {"change": 0.03},
                    "csi": {"change": 0.02},
                    "far": {"change": -0.01},
                    "false_per_1000": {"change": 1.0},
                },
                "5": {"fss33": {"change": 0.1}},
                **{
                    k: {"counts": {"predicted_echo": [9, 9]}, "fss33": {"change": 0.0}}
                    for k in ["35", "45"]
                },
            },
            "equal_area20": {"change": 0.001},
            "movement20": {"stale": {"change": 0.01}, "retained": {"change": -0.01}},
        }
        self.assertEqual(
            card.screen(values, values, 1)["decision"], "independent check only"
        )
        self.assertEqual(
            card.screen(values, values, 1, True)["failed"], ["paired_gain"]
        )
        self.assertEqual(card.screen(values, values, 0)["failed"], ["false_coverage"])
        more = copy.deepcopy(values)
        more["movement20"]["stale"]["change"] = 0.011
        self.assertEqual(card.screen(more, values, 1)["failed"], ["stale"])
        with self.assertRaises(ValueError):
            card.screen(values, values, -1)
