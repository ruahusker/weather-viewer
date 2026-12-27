"""Verify matched measurements and storm transitions in the FART comparison."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_lifetime import audit, render, scoring
from scripts.fart_moisture import late_replay


class LifetimeScores(unittest.TestCase):
    def setUp(self) -> None:
        # Four cells linger, continue, form and remain dry. The last two
        # are observed only once. They cannot enter any change statistic.
        self.y = np.zeros((3, 128, 128), "f")
        self.y[0, 60, 60:66] = [20, 20, 0, 0, np.nan, 20]
        self.y[1:, 60, 60:66] = [0, 20, 20, 0, 20, np.nan]
        self.y[:, 70, 70] = 45
        self.rows = [
            {
                "maps": np.zeros((2, 128, 128), "f"),
                "support": np.ones((128, 128), bool),
                "name": "OAX",
                "valid": 491000 + i,
                "lead": 36 + i,
                "offset": i,
                "at": np.array([450, 650]),
                "primary": True,
            }
            for i in range(3)
        ]
        for r in self.rows:
            r["maps"][:, 70, 70] = 45
        self.rows[0]["maps"][:, 60, 60:66] = [20, 20, 0, 0, 20, 20]
        for r in self.rows[1:]:
            r["maps"][0, 60, 60:66] = [25, 0, 0, 25, 20, 0]
            r["maps"][1, 60, 60:66] = [0, 24, 23, 0, 20, 25]

    def test_two_hour_scores_match_independent_scorer(self) -> None:
        a, b = self.rows[0], self.rows[2]
        y = self.y[[0, 2]]
        old = late_replay.compare(a["maps"], b["maps"], y)
        v = scoring.pair(a, b, *y)
        np.testing.assert_array_equal(v["common"], old["common"])
        np.testing.assert_array_equal(v["transitions"], old["transition"])
        np.testing.assert_array_equal(
            v["common"][:3], [[1, 1, 0], [2, 1, 2], [1, 0, 1]]
        )
        np.testing.assert_array_equal(v["transitions"][:, 0], [[1, 1, 0], [1, 1, 1]])
        np.testing.assert_array_equal(v["transitions"][:, 1], [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(v["span"], 2)
        ref = scoring.single(b, np.where(np.isfinite(y[0]), y[1], np.nan))
        np.testing.assert_array_equal(ref["scores"], old["scores"])
        np.testing.assert_array_equal(ref["placed"], old["matched"])
        np.testing.assert_array_equal(ref["edits"], [[2, 2], [2, 0]])

    def test_recount_including_ties_and_missing_neighbors(self) -> None:
        rng = np.random.default_rng(700)
        for density in (0, 0.04, 0.36, 1.0):
            y = rng.choice([0.0, 10.0, 20.0, 35.0, 45.0], size=self.y.shape).astype("f")
            y[rng.random(y.shape) < 0.09] = np.nan
            for i, row in enumerate(self.rows):
                maps = row["maps"]
                maps[:] = rng.choice([0, 15, 21, 21, 21, 32], size=maps.shape)
                maps[1, rng.random(y.shape[1:]) < density] = 0
                maps[:, 20:23, 35:41] = 38
                report = scoring.single(row, y[i])
                np.testing.assert_array_equal(
                    audit.contingency(maps, y[i]), report["scores"][:, :, :4]
                )
                raw, equal = audit.fractions(maps, y[i])
                np.testing.assert_allclose(
                    raw, report["scores"][:, 1, 4:6], rtol=4e-7, atol=1e-7
                )
                np.testing.assert_allclose(
                    equal, report["placed"], rtol=4e-7, atol=1e-7
                )
            for i, j in scoring.SPANS:
                before, after = self.rows[i], self.rows[j]
                result = scoring.pair(before, after, y[i], y[j])
                for k, v in audit.motion(
                    before["maps"], after["maps"], y[i], y[j]
                ).items():
                    np.testing.assert_array_equal(v, result[k])

    def test_fixed_set_catches_removed_prior_hit_and_drops_missing(self) -> None:
        self.rows[0]["maps"][1, 60, 61] = 0
        v = scoring.pair(*self.rows[:2], *self.y[:2])
        np.testing.assert_array_equal(v["fixed"], [[1, 1, 0], [2, 1, 2]])
        np.testing.assert_array_equal(v["common"][:2], [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(v["common"].sum(axis=0)[0], 128**2 - 3)
        s = scoring.single(self.rows[1], self.y[1])
        np.testing.assert_array_equal(s["scores"][:, 1, 0], [128**2 - 1] * 2)
        np.testing.assert_array_equal(s["edits"], [[2, 2], [2, 0]])

    def test_different_storm_or_launch_is_rejected(self) -> None:
        for key, value in (
            ("name", "XYZ"),
            ("valid", 491002),
            ("lead", 38),
            ("at", np.array([451, 650])),
            ("primary", False),
            ("support", np.zeros((128, 128), bool)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                scoring.pair(self.rows[0], self.rows[1] | {key: value}, *self.y[:2])
        with self.assertRaises(ValueError):
            scoring.single(self.rows[1] | {"lead": 14}, self.y[1])
        with self.assertRaises(ValueError):
            scoring.single(self.rows[0], np.full((128, 128), np.nan))
        self.rows[1]["maps"][1, 70, 70] = 44
        with self.assertRaises(ValueError):
            scoring.single(self.rows[1], self.y[1])

    def test_timing_denominators_and_equal_area(self) -> None:
        singles = [
            scoring.single(row, y) for row, y in zip(self.rows, self.y, strict=True)
        ]
        pairs = [
            scoring.pair(self.rows[i], self.rows[j], self.y[i], self.y[j])
            for i, j in scoring.SPANS
        ]
        data = scoring.pack(singles) | scoring.pack(pairs, "pair_")
        totals = scoring.group(data, np.ones(3, bool), np.ones(3, bool), draws=10)
        self.assertEqual(totals["weeks"], 1)
        self.assertEqual(totals["movement20"]["pairs"], 2)
        outcome = totals["two_hour20"]
        self.assertEqual(outcome["stale"]["change"], -1)
        self.assertEqual(outcome["retained"]["change"], 0.5)
        self.assertEqual(outcome["separation"]["change"], 1.5)
        self.assertEqual(outcome["exit_csi"]["candidate"], 1)
        self.assertEqual(outcome["onset_csi"]["candidate"], 1)
        self.assertEqual(totals["equal_area20"]["cells_per_method"], 12)
        with self.assertRaises(ValueError):
            scoring.card(data, independent=True, draws=10)

    def test_continuous_ramp_and_default_limits(self) -> None:
        self.assertEqual(
            [render.ramp(x) for x in [13, 14, 15, 24, 60]], [0, 0, 0, 1, 1]
        )
        self.assertTrue(all(render.ramp(x) < render.ramp(x + 1) for x in range(15, 24)))
        for hour in [12, 61]:
            with self.assertRaises(ValueError):
                render.ramp(hour)
        with self.assertRaises(ValueError):
            render.Rule(timing=float("nan"))

    def test_unedited_control_just_below_35_is_preserved(self) -> None:
        domain = np.ones((3, 3), bool)
        base = np.full(domain.shape, 34.999916, "f")
        render.check(base, base.copy(), domain)
        for z in (34.997, 35.0):
            other = base.copy()
            other[1, 1] = z
            with self.assertRaises(ValueError):
                render.check(base, other, domain)


if __name__ == "__main__":
    unittest.main()
