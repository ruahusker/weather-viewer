"""Check exact attribution independent of meteorological skill."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_agent import action_replay as a
from scripts.fart_agent import attribute as at
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import national_evaluate as ne


class LockedEffects(unittest.TestCase):
    def test_disable_each_control_without_changing_original(self) -> None:
        values = np.asarray([[4.0, -6.0, 1.2]] * 4, dtype="f")
        band = a.w.Decision("one", (6, 5), 120, values.copy())
        first, second = (a.factors([band], name) for name in a.FACTORS)
        for layer in (first, second):
            self.assertEqual(layer[0].center, band.center)
            self.assertEqual(layer[0].width_km, band.width_km)
        np.testing.assert_array_equal(band.hours, values)
        np.testing.assert_array_equal(first[0].hours[:, :2], values[:, :2])
        np.testing.assert_array_equal(second[0].hours[:, 2], values[:, 2])
        for h in (1, 2, 3, 4):
            full = a.w.changes([band], (301, 301), h)
            motion = a.w.changes(first, (301, 301), h)
            cond = a.w.changes(second, (301, 301), h)
            np.testing.assert_array_equal(motion[0], full[0])
            np.testing.assert_array_equal(motion[1], 1.0)
            np.testing.assert_array_equal(cond[0], 0.0)
            np.testing.assert_array_equal(cond[1], full[1])
        with self.assertRaises(ValueError):
            a.factors([band], "other")

    def test_additive_interaction(self) -> None:
        row = at.effects({"physics": 12, "motion": 18, "condensation": 10, "agent": 20})
        self.assertEqual(row["interaction"], 4)
        self.assertEqual(row["motion"], 8)
        self.assertEqual(row["condensation"], 0)
        self.assertEqual(row["total"], 8)
        row = at.effects({"physics": None, "motion": 1, "condensation": 0, "agent": 1})
        self.assertIsNone(row["motion"])
        with self.assertRaises(ValueError):
            at.effects({"physics": 0})

    def test_replay_identical_to_control(self) -> None:
        mask = np.ones((40, 40), bool)
        mask[0, :12] = False
        truth = np.zeros((4, mask.sum()), "f")
        truth[:, 110:220] = 36
        truth[2, 20:25] = np.nan
        y = {k: truth for k in e.RADAR}
        data = np.nan_to_num(truth)
        original = {k: {m: data.copy() for m in (*e.RADAR, *e.SCORED)} for k in e.NAMES}
        for key in e.RADAR:
            original["agent"][key][:, 110:120] = 0
        original["agent"]["precip_mm"][:, 110:120] = 0
        obs = [{k: truth[i] for k in e.RADAR} for i in range(4)]
        ref = e.radar_summary(
            {
                k: {j: ne.expand(mask, v[j], -32.0) for j in e.RADAR}
                for k, v in original.items()
            },
            [{k: ne.expand(mask, v) for k, v in row.items()} for row in obs],
        )
        checks = {"motion": original["agent"], "condensation": original["physics"]}
        row = at.score_radar(mask, checks, y, ref)["reflectivity"]["20"]["pooled"]
        self.assertEqual(row["hits"]["motion"], -40)
        self.assertEqual(row["fss33"]["condensation"], 0)
        ids = np.asarray([4, 20, 113])
        gauge = {k: truth[:, ids] for k in e.SCORED}
        base = ne.weather(original, gauge, ids)["precip_mm"]
        change = at.score_qpf(checks, ids, gauge["precip_mm"], base)
        self.assertEqual(change["total"]["mae"]["condensation"], 0)
        self.assertEqual(change["total"]["mae"]["motion"], 72)
        base["physics"]["total"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            at.score_qpf(checks, ids, gauge["precip_mm"], base)
