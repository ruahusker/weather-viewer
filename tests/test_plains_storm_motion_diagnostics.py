"""Disjoint forecast masks, issue controls and omission diagnostics."""

import unittest

import numpy as np

from scripts.fart_unified import motion_bundle, motion_net, motion_score
from scripts.fart_unified import weather_influence as influence


class CalendarTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = {
            "prior": np.zeros((2, 2, 128, 128), dtype="u1"),
            "lead": np.array([8, 55]),
            "site": np.array(["ABC", "DEF"]),
            "issue": np.array([1248, 1308]),
        }
        self.data = {
            **{k: v[1:].copy() for k, v in self.previous.items() if k != "prior"},
            "current": np.zeros((1, 128, 128), dtype="u1"),
            "v": np.zeros((1, 32, 32, 2), dtype="f4"),
            "ok": np.ones((1, 32, 32), bool),
        }

    def test_calendar_and_terrain_match(self) -> None:
        np.testing.assert_array_equal(
            motion_bundle.validate(self.previous, self.data), [1]
        )
        self.data["current"][0, 1] = 255
        with self.assertRaises(ValueError):
            motion_bundle.validate(self.previous, self.data)
        self.previous["prior"][1, :, 1] = 255
        np.testing.assert_array_equal(
            motion_bundle.validate(self.previous, self.data), [1]
        )
        self.data["issue"][0] += 1
        with self.assertRaises(ValueError):
            motion_bundle.validate(self.previous, self.data)

    def test_unknown_velocity_must_be_zeroed(self) -> None:
        self.data["ok"][0, 2] = False
        self.data["v"][0, 2, 4, 1] = 1
        with self.assertRaises(ValueError):
            motion_bundle.validate(self.previous, self.data)


class DiagnosticsTests(unittest.TestCase):
    def test_equal_wind_inputs_match_reversed_forecast(self) -> None:
        models = {k: [motion_net.Motion(k).eval()] for k in motion_score.METHODS[:-1]}
        x = np.zeros((2, 3, 128, 128), dtype="u1")
        a = np.zeros((2, motion_score.fields.TOTAL, 32, 32), "f")
        values = motion_score.forecast(models, x, a, a, np.zeros((2, 5), "f"), "cpu")
        self.assertEqual(values.shape, (2, 4, 6, 128, 128))
        np.testing.assert_allclose(values[:, 1], values[:, -1])

    def test_score_allows_missing_middle_only_when_irrelevant(self) -> None:
        x = np.zeros((3, 128, 128), "u1")
        x[0, 2, 1:6] = 95
        x[1, 2, 1:6] = [0, 45, 100, 10 * 4, 80]
        x[2, 2, 1:6] = [100, 65, 105, 100, 75]
        y = np.zeros_like(x)
        y[0, 2, 1:6] = [2, 2, 2, 1, 2]
        y[1, 2, 1:6] = [2, 1, 2, 2, 0]
        y[2, 2, 1:6] = [2, 1, 1, 1, 2]
        expected = dict(
            zip(motion_score.POP, [5, 5, 1, 4, 1, 1, 2, 1, 2, 4], strict=True)
        )
        p = np.broadcast_to(
            (np.arange(1, 7) / 10)[None, :, None, None], (4, 6, 128, 128)
        ).copy()
        point, space, rank = motion_score.terms(x, y, p)
        self.assertEqual(space.shape, (2, 4, 2))
        for j, k in enumerate(motion_score.POP):
            np.testing.assert_array_equal(point[j, :, 0], expected[k])
            np.testing.assert_allclose(
                point[j, :, 2], expected[k] * (motion_score.TARGETS[j] + 1) / 10
            )
        self.assertEqual(rank[motion_score.RANK.index("hit2"), 0, 0], 1)
        self.assertEqual(rank[motion_score.RANK.index("reset"), 0, 2], 0)
        x[:, 2, 2] = 255
        with self.assertRaises(ValueError):
            motion_score.terms(x, y, p)


class OmissionTests(unittest.TestCase):
    def test_utc_window_excludes_all_rows_at_start_until_next_72_hours(self) -> None:
        t = np.array([172, 100, 106, 100, 251])
        n = np.array([5, 3, 4, 5, 1], dtype="u8")
        b = np.array([1, 0, 3, 2, 1], dtype="u8")
        c = np.array([3, 2, 1, 1, 1], dtype="u8")
        sites = np.array(list("ABACA"))
        out = influence.sensitivity(n, b, c, sites, t)
        self.assertEqual(
            (out["total"], out["delta"], out["pos"], out["neg"]), (18, 1, 2, 2)
        )
        for k, groups in {
            "site": [sites == s for s in set(sites)],
            "date": [t // 24 == d for d in set(t // 24)],
            "window": [(s <= t) & (t < s + 72) for s in set(t)],
        }.items():
            values = [
                (c.astype(int) - b.astype(int))[~v].sum() / n[~v].sum() for v in groups
            ]
            np.testing.assert_allclose(out[k]["omit_one"], [min(values), max(values)])
        self.assertEqual(out["window"]["rows"][1][1:], [12, -1])

    def test_single_event_is_inconclusive(self) -> None:
        x = np.array([2, 3])
        d = influence.sensitivity(x, x, x, np.array(["A", "A"]), np.array([5000, 5010]))
        self.assertFalse(d["site"]["complete"] or d["window"]["complete"])
        with self.assertRaises(ValueError):
            influence.sensitivity(x, x + 1, x, x, x)

    def test_increment_uses_unchanged_reference_hits(self) -> None:
        a = {
            k: np.array([1, 1])
            for k in (
                "pair_valid",
                "pair_primary",
                "pair_start",
                "pair_offset",
                "pair_site",
            )
        }
        a["pair_base"] = np.array([35, 36])
        a["pair_span"] = np.array([2, 2])
        a["pair_fixed"] = np.array([[[10, 3, 8], [5, 2, 1]]] * 2)
        a["pair_common"] = np.array([[[9, 2, 7], [4, 2, 1]]] * 2)
        b = {k: v.copy() for k, v in a.items()}
        b["pair_fixed"][1, :, 2] = [5, 2]
        b["pair_common"][1, :, 2] = [4, 2]
        r = influence.compare(a, b)
        self.assertEqual(r["all"]["stale"]["total"], 9)
        self.assertEqual(r["fixed"]["stale"]["delta"], 2)
        self.assertEqual(r["increment"]["stale"]["delta"], -3)
        self.assertEqual(r["increment"]["retained"]["delta"], 1)
        b["pair_fixed"][1, 0, 1] += 1
        with self.assertRaises(ValueError):
            influence.compare(a, b)
        b["pair_issue"] = np.array([2, 2])
        with self.assertRaisesRegex(ValueError, "Calendar"):
            influence.compare(a, b)
