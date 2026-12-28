"""Target-only FART retraining and pre-map verification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_unified import arrays
from scripts.fart_unified import polar_daily as daily
from scripts.fart_unified import polar_fit as fit
from scripts.fart_unified import polar_maps as maps
from scripts.fart_unified import polar_predict as pred
from scripts.fart_unified import polar_probability as prob
from scripts.fart_unified import polar_rescore as repeat
from scripts.fart_unified import polar_targets as targets
from scripts.fart_unified import storm_daily_frames as frames
from scripts.fart_unified import storm_daily_objects as objects


class TrainingScreenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.echo = np.zeros((128, 128), "f")
        self.echo[:2, :4] = 23
        self.echo[12:16] = np.nan
        self.old = targets.counts(self.echo)
        clean = self.echo.copy()
        clean[0, :2] = 7
        self.new = targets.counts(clean)
        s = next(iter(targets.ANTENNAS))
        self.key = targets.key(s, 465600)
        self.data = arrays.Corpus(
            np.arange(3),
            np.stack([self.old] * 3),
            np.array([465598, 465570, 465571]),
            np.array([2, 30, 30]),
            np.full(3, 2023),
            np.full(3, s),
        )

    def test_same_site_and_verification_share_exact_cleaned_label(self) -> None:
        fit.substitute(self.data, np.array([0, 1]), self.key, self.old, self.new)
        np.testing.assert_array_equal(
            self.data.target, np.stack([self.new, self.new, self.old])
        )
        np.testing.assert_array_equal(self.data.x, np.arange(3))
        np.testing.assert_array_equal(self.data.hour, [465598, 465570, 465571])

    def test_mismatched_label_or_clock_rejected(self) -> None:
        for ids in ([], [0, 2]):
            with self.assertRaises(ValueError):
                fit.substitute(
                    self.data, np.array(ids, int), self.key, self.old, self.new
                )
        with self.assertRaises(ValueError):
            fit.substitute(self.data, np.array([0, 1]), self.key, self.new, self.new)
        changed = self.new.copy()
        changed[3, 0, 0] = 1
        with self.assertRaises(ValueError):
            fit.substitute(self.data, np.array([0, 1]), self.key, self.old, changed)
        np.testing.assert_array_equal(self.data.target, np.stack([self.old] * 3))

    def test_development_only(self) -> None:
        for g in ("reserve", "2026", "independent", "train"):
            with self.assertRaises(ValueError):
                pred.folder(Path("."), g)
            with self.assertRaises(ValueError):
                pred.method(g, "none")
        self.assertEqual(set(maps.REGIONAL), set(pred.GROUPS))

    def test_unchanged_threshold_categories_and_small_roundoff(self) -> None:
        a = np.array([0, 7, 19.999999, 22, 37], "f")
        b = a.copy()
        b[1] = np.nextafter(b[1], np.float32(9))
        self.assertGreater(maps.check(a, b), 0)
        b[2] = 20
        with self.assertRaises(ValueError):
            maps.check(a, b)
        with self.assertRaises(ValueError):
            maps.check(a, a + np.float32(0.001))

    def test_non_scored_channels_also_locked(self) -> None:
        t = 465600
        x = arrays.Launch(t, np.array(["AAA"]), np.array([39]), np.empty(0))
        v = np.full((1, 32, 32, 6), 0.25, "f2")
        p = np.stack([v[..., 1], v[..., 1]], axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d / f"{t}.npz"
            np.savez(
                f,
                method="one",
                site=x.sites,
                lead=x.leads,
                issue=x.t,
                p=p,
                sha=pred.raw_digest(v),
            )
            rec = {"method": "one", "files": {str(t): pred.digest(f)}}
            np.testing.assert_array_equal(pred.read(d, rec, x, v), p)
            v[0, 1, 2, -1] = 0.4
            with self.assertRaises(ValueError):
                pred.read(d, rec, x, v)
            x.leads += 1
            with self.assertRaises(ValueError):
                pred.read(d, rec, x)

    def test_brier_equals_explicit_scoring_at_measured_cells(self) -> None:
        rng = np.random.default_rng(14)
        ok = rng.random((128, 128)) < 0.7
        event = ok & (rng.random(ok.shape) > 0.83)
        both = np.stack([event, event & (rng.random(ok.shape) > 0.21)])
        p = rng.random((2, 32, 32)).astype("f2")
        stats = prob.part(p, ok, both)
        for k, truth in enumerate(both):
            self.assertEqual(stats[k, 0], ok.sum())
            self.assertEqual(stats[k, 1], truth.sum())
            for i, model in enumerate(p):
                full = model.astype("d").repeat(4, 0).repeat(4, 1)
                self.assertAlmostEqual(
                    stats[k, 4 + i], np.sum((full[ok] - truth[ok]) ** 2)
                )
                self.assertAlmostEqual(stats[k, 2 + i], np.sum(full[ok]))

    def test_unequal_exposure_and_ties_in_scene_auc(self) -> None:
        v = np.array([0, 0, 0.4, 0.7])
        wet = np.array([1, 3, 0, 4])
        obs = np.array([4, 3, 8, 6])
        a = np.repeat(v, wet)
        b = np.repeat(v, obs - wet)
        diff = a[:, None] - b[None, :]
        self.assertEqual(
            prob.credit(v, wet, obs), (diff > 0).sum() + 0.5 * (diff == 0).sum()
        )
        self.assertEqual(prob.credit(v * 0, wet, obs), 0.5 * diff.size)
        self.assertEqual(prob.credit(v, wet * 0, obs), 0)

    def test_thinner_screen_cannot_add_a_hit(self) -> None:
        a = np.isfinite(self.echo)
        obs = np.stack([self.echo >= 20] * 2)
        obs[1, 8, 8] = True
        with self.assertRaises(ValueError):
            prob.part(np.ones((2, 32, 32)), a, obs)
        obs[1, 8, 8] = False
        obs[0, 12, 10] = True
        with self.assertRaises(ValueError):
            prob.part(np.ones((2, 32, 32)), a, obs)

    def test_missing_data_never_treated_as_a_negative_observation(self) -> None:
        use = repeat.Masks.__new__(repeat.Masks)
        use.used = set()
        use.visited = set()
        use.requested = use.measured = 0
        use.rec = {"files": {}, "measured": 1, "requested": 2}
        missing = np.full((128, 128), np.nan, "f")
        self.assertFalse(use.get("S", 24, missing).any())
        self.assertFalse(use.get("S", 25, np.zeros_like(missing)).any())
        use.validate()
        with self.assertRaises(ValueError):
            use.get("S", 24, missing)

    def test_station_lead_tie_break_precedes_radar_intensity(self) -> None:
        flags = np.ones(len(daily.ground.MEASURES), bool)
        values = np.full((128, 128), 25.0, "f")
        absent = np.full_like(values, np.nan)
        dry = np.zeros_like(values, bool)
        row = (1, 2)
        complete = (values, values, values, dry)
        gap = (values, values, absent, dry)
        best = {}
        daily.offer(best, row, "AAA", 48, 65, 64, flags, complete)
        daily.offer(best, row, "AAA", 37, 65, 64, flags, gap)
        daily.offer(best, row, "AAA", 44, 65, 64, flags, complete)
        self.assertIsNone(best[row][1])
        daily.offer(best, row, "AAA", 52, 64, 64, flags, complete)
        self.assertTrue(best[row][1][0])
        self.assertEqual(len(best), 1)

    def test_station_skill_excludes_missing_and_uses_observed_union(self) -> None:
        ok = np.array([True, True, True, True, False, False, True])
        dry = ok.copy()
        dry[1:3] = False
        base = np.zeros(len(daily.ground.FEATURES), bool)
        base[0] = base[3] = True
        both = np.zeros_like(base)
        both[0] = both[1] = both[4] = True
        sample = {
            (0, 20): ((), base, dry),
            (1, 20): ((), both, ok),
            (2, 20): ((), None, dry),
        }
        result = daily.summarize(sample)
        self.assertEqual(result["complete"], 2)
        self.assertEqual(result["incomplete"], 1)
        for metric in result["ground_csi"].values():
            self.assertEqual(metric["r29a"], 0.5)
            self.assertEqual(metric["candidate"], 1)
            self.assertEqual(metric["interval"], [0.5, 0.5])

    def test_one_time_block_for_all_three_hours(self) -> None:
        # The first hour falls just inside the 72 h buffer following F60.
        previous = np.array([1000])
        for offset in (0, 1, 2):
            self.assertEqual(frames.select(1096, 36, offset, previous), (1134, False))
            self.assertEqual(frames.select(1097, 36, offset, previous), (1135, True))
        with self.assertRaises(ValueError):
            frames.select(1097, 36, 3, previous)

    def test_frame_check_uses_only_measured_pixels(self) -> None:
        y = np.full((128, 128), np.nan, "f")
        y[2, :2] = [28, 0]
        m = np.full((2, 128, 128), 24.0, "f")
        m[1, 2, 0] = 0
        q = np.array([[2, 1, 2, 1], [2, 1, 1, 0]])
        frames.checked(y, m, q)
        m[0, 2, 0] = 0
        with self.assertRaises(ValueError):
            frames.checked(y, m, q)

    def test_can_never_claim_an_equal_count_with_a_larger_list(self) -> None:
        data = np.zeros((1, 2, 2, 2, 2, 2, 3), "i4")
        larger = data.copy()
        larger[0, 1, 0, 0, 0, 1, 1] = 1
        with self.assertRaises(ValueError):
            objects.report(data, larger, np.array([3000]))


if __name__ == "__main__":
    unittest.main()
