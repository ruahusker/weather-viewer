"""Development scene accounting, reproducible selection and dual-polarization checks."""

import unittest

import numpy as np

from scripts.fart_moisture import metrics
from scripts.fart_unified import polar_audit as polar
from scripts.fart_unified import scene_audit as audit
from scripts.fart_unified import scene_plot as plot


class Scenes(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((64, 64), np.float32)
        self.y[:2] = np.nan
        self.y[20:31, 20:31] = 20
        self.x = np.zeros((2, *self.y.shape), np.float32)
        self.ok = np.ones_like(self.y, bool)
        self.dry = np.ones_like(self.ok)

    def info(self, perturb: int = 0) -> dict:
        ref = metrics.Match(self.y, self.x[0])
        scored = np.stack([ref.score(x)[1] for x in self.x])
        scored[0, 0] += perturb
        f = audit.describe(self.y, self.ok, self.dry, self.x, scored)
        return dict(f, site="ABC", lead=50, issue=100)

    def test_unmeasured_cell_is_neither_a_hit_nor_a_false_alarm(self) -> None:
        self.x[1, 1, 1] = 22
        a = self.info()
        self.assertEqual(a["measured"][-1], [0, 0])
        self.assertEqual(a["entire"][-1], [0, 1])
        self.assertEqual((a["dry_hits"], a["gap"]), (121, 128))
        self.assertEqual(a["fss"], [0, 0])
        b = audit.summarize([a])
        self.assertEqual(b["support"]["measured"]["5"]["neither"], 1)
        self.assertEqual(b["support"]["entire"]["5"]["neither"], 0)
        self.assertEqual(b["missed"], 121)

    def test_selection_uses_frozen_areas_and_percentiles(self) -> None:
        lost = self.info()
        self.x[1] = np.nan_to_num(self.y)
        gained = self.info()
        self.assertAlmostEqual(gained["delta"], 1)
        self.assertEqual(audit.summarize([gained])["candidate_only"], 1)
        active = [dict(gained, issue=200 + i, delta=i / 10) for i in range(11)]
        tiny = dict(gained, observed=120, eligible=False)
        rows = [tiny, dict(gained, lead=35), *reversed(active), lost]
        ex = audit.select(rows)
        self.assertEqual([s["issue"] for s in ex["examples"]], [201, 205, 209, 100])
        self.assertEqual(ex["active"], 11)
        with self.assertRaises(ValueError):
            audit.select(active)

    def test_bad_data_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit.Calendar(None, "reserve")
        with self.assertRaises(ValueError):
            self.info(1)
        self.x[0, 2, 2] = 5
        with self.assertRaises(ValueError):
            self.info()
        self.dry[2, 2] = False
        self.assertEqual(self.info()["measured"][0], [1, 0])
        self.y[20, 20] = 19.5
        self.assertFalse(self.info()["eligible"])
        self.assertEqual(audit.summarize([])["events"], 0)

    def test_classes_never_paint_missing_as_clear(self) -> None:
        z = np.r_[np.nan, -32, 4.9, 5, 19.5, 20, 55]
        np.testing.assert_array_equal(
            plot.classes(z, np.isfinite(z)), [0, 1, 1, 2, 3, 4, 7]
        )
        with self.assertRaises(ValueError):
            plot.classes(z, np.ones(len(z), bool))


class PolarAudit(unittest.TestCase):
    def test_native_exceptions(self) -> None:
        z = np.array([22, 25, 30, 49, 50, 68])
        rho = np.array([0.779, 0.78, np.nan, 0.88, 0.5, np.nan])
        np.testing.assert_array_equal(
            polar.screen(z, rho, 0.78, False), [-32, 25, 30, 49, 50, 68]
        )
        np.testing.assert_array_equal(
            polar.screen(z, rho, 0.9, False), [-32, -32, 30, -32, 50, 68]
        )
        np.testing.assert_array_equal(
            polar.screen(z, rho, 0.95, True), [-32, -32, -32, -32, 50, 68]
        )
        with self.assertRaises(ValueError):
            polar.screen(z, rho[1:], 0.95, True)

    def test_sample_fixed_independently_of_input_order(self) -> None:
        a = {"lead": 36, "site": "DEF", "measured": [[0, 0]], "observed": 121}
        x = [dict(a, issue=i) for i in range(100)]
        x.extend(
            (
                dict(a, issue=200, lead=35),
                dict(a, issue=201, observed=120),
                dict(a, issue=202, measured=[[0, 1]]),
                dict(a, issue=203, measured=[[1, 0]]),
            )
        )
        s = polar.choose(x)
        self.assertEqual(s, polar.choose(x[::-1]))
        self.assertEqual(s["neither"]["total"], 100)
        self.assertEqual(len(s["neither"]["sample"]), 48)
        self.assertEqual(s["candidate_only"]["total"], 1)
        self.assertEqual(s["reference"]["total"], 1)


class RiskRanking(unittest.TestCase):
    def test_ties_and_single_class(self) -> None:
        from scripts.fart_unified import silent_risk as a

        wet = np.array([False, True, False, True])
        p = np.stack([wet.astype(float), np.ones(4), ~wet], axis=1)
        wins, pairs = a.counts(wet, p)
        np.testing.assert_array_equal(wins, [4, 2, 0])
        np.testing.assert_array_equal(pairs, [4, 4, 4])
        self.assertFalse(a.counts(np.zeros(4, bool), p).any())
        with self.assertRaises(ValueError):
            a.counts(wet, p + np.nan)

    def test_direct_census_and_fixed_footprint(self) -> None:
        from scripts.fart_unified import silent_risk as a

        y = np.full((128, 128), np.nan)
        y[1:4, 1:4] = 30
        y[4, 4] = 35
        y[11, 10] = 21
        self.assertEqual(
            a.census(y), {"observed": 11, "cells": 11, "strong": 1, "core": 10}
        )
        p = np.ones((len(a.ARMS), 32, 32))
        q = np.ones((len(a.ARMS), 4, 4))
        p[:, :8] = 0
        q[:, 3] = 0
        np.testing.assert_array_equal(a.inputs(p, q), np.ones((len(p), 3)))
        with self.assertRaises(ValueError):
            a.cohort(None, "reserve")

    def test_equal_quota_and_fss_match_regular_verification(self) -> None:
        from scripts.fart_unified import silent_location as a

        y = np.zeros((64, 64), "f")
        y[:2] = np.nan
        y[20:29, 20:41] = 25
        ok = np.isfinite(y)
        p = np.stack([np.nan_to_num(y), np.zeros_like(y)])
        f = a.choose(p, ok, np.random.default_rng(2))
        self.assertFalse(f[~ok].any())
        self.assertEqual(
            f.sum((0, 1)).tolist(), [round(ok.sum() * q) for q in a.QUOTAS] * len(p)
        )
        c = a.count(y, f)
        ref = metrics.Match(y, np.zeros_like(y))
        for i, x in enumerate(np.moveaxis(f, -1, 0)):
            old = ref.score(x * 20)[1]
            np.testing.assert_allclose(c[i, [0, 1, 3, 4, 5, 6]], old[2:8], atol=1e-5)
        with self.assertRaises(ValueError):
            a.count(y, ~f)


class CorrectHits(unittest.TestCase):
    def test_only_nested_screens_can_reduce_hits(self) -> None:
        from scripts.fart_unified import polar_hits as h

        b = np.array([21, 0, 33, 0])
        m = np.array([20, 22, 0, 0])
        proposed = h.groups(b, m, np.array([False, True, False, False]))
        self.assertFalse(proposed[-1].any())
        alone = h.groups(b * 0, m, np.zeros_like(b, bool))
        np.testing.assert_array_equal(alone[1], alone[-1])
        y = np.array(
            [[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 0]], bool
        )
        hits = h.matched(y, proposed)
        np.testing.assert_array_equal(hits[0], [2, 2, 1, 1, 1, 1, 0])
        d = h.totals({"example": {"hits": hits, "calls": proposed.sum(1)}})
        self.assertEqual(d["original"]["new"]["precision"], 1)
        self.assertEqual(d["rho90"]["new"]["precision"], 0)
        self.assertIsNone(d["rho95"]["candidate_alone"]["precision"])
        y[2, 1] = True
        with self.assertRaises(ValueError):
            h.matched(y, proposed)
        with self.assertRaises(ValueError):
            h.run(None, "reserve")

    def test_bad_counts_block_a_summary(self) -> None:
        from scripts.fart_unified import polar_hits as h

        with self.assertRaises(ValueError):
            h.groups(np.array([3]), np.array([4]), np.array([1]))
        hits = np.zeros((len(h.TESTS), len(h.NAMES)))
        hits[0, 1] = 1
        with self.assertRaises(ValueError):
            h.totals({"bad": {"calls": np.ones(len(h.NAMES)), "hits": hits}})
