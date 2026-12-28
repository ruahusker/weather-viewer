"""Physical scores use one vote per informative scene under a fixed count."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import forcing_survival as fs


class SurvivalTests(unittest.TestCase):
    def test_scores_preserve_order_and_rotation(self) -> None:
        z = np.zeros((32, 32, len(fs.opportunities.SIGNALS)), "f")
        ok = np.ones(z.shape[:2], bool)
        i = fs.opportunities.SIGNALS.index("rh_change")
        k = fs.CANDIDATES.index("rh_change")
        z[0, 0, i] = 0.125
        z[-1, -1, i] = -0.125
        a = fs.ranks(z, ok)
        self.assertEqual(a.shape, (len(fs.NAMES) - 2, 128, 128))
        self.assertTrue(np.all(a[k, :4, :4] > 0.5))
        self.assertTrue(np.array_equal(a[k], a[-1, ::-1, ::-1]))
        ok[0, 0] = False
        b = fs.ranks(z, ok)
        self.assertTrue(np.all(b[:, :4, :4] == 0.5))
        self.assertEqual(b[k, -1, -1], b[-1, -1, -1])
        with self.assertRaises(ValueError):
            fs.ranks(z[:, :31], ok)

    def test_scene_weighting_and_eligibility(self) -> None:
        n = len(fs.NAMES)
        values = np.zeros((2, len(fs.timing_skill.STRATA), n, 8))
        values[:, :, :, 4] = 1
        values[0, :, :, 0:3] = [10, 5, 4]
        values[1, :, :, 0:3] = [1000, 500, 400]
        values[0, :, 2, 5] = 1
        ticks = np.array([400100, 400400])
        card = {"retained": {"eligible": 505}, "stale": {"eligible": 505}}
        with patch.object(fs.timing_skill, "DRAWS", 60):
            r = fs.summarize(values, ticks, card)["common"]
            self.assertEqual(r["informative"], 2)
            self.assertEqual(r["methods"][fs.NAMES[2]]["auc"], 0.5)
            self.assertNotIn("brier", r["methods"][fs.NAMES[2]])
            self.assertNotIn("mean", r["methods"][fs.NAMES[2]])
            card["stale"]["eligible"] = 504
            with self.assertRaises(ValueError):
                fs.summarize(values, ticks, card)
