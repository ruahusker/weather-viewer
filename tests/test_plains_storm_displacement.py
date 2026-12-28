"""Diagnostics must locate known storms without using missing radar as clear."""

from __future__ import annotations

import unittest

import numpy as np
from pyproj import Geod

from pipeline.plains import extended_grid as grid
from scripts.fart_storm import clock_replay, recount
from scripts.fart_storm import displacement as d


class PositionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = np.diag([1 / 3.0, -1 / 3.0])
        self.ok = np.ones((128, 128), bool)
        self.truth = np.zeros_like(self.ok)
        self.truth[50:65, 60:75] = True

    def test_signed_shift(self) -> None:
        for east, north in ((0, 0), (30, 15), (-45, 0), (0, -60)):
            f = np.roll(self.truth, (-north // 3, east // 3), axis=(0, 1))
            shift = d.Shift.make(self.ok, self.ok, self.matrix)
            scores = shift.score(self.truth, f)
            i = (scores[:, 0] / scores[:, 1]).argmax()
            self.assertEqual(d.POSITIONS[i], (east, north))
            self.assertAlmostEqual(scores[i, 0] / scores[i, 1], 1.0, 11)
            self.assertAlmostEqual(scores[i, 2] / scores[i, 3], 1.0, 11)
            totals, rows = d.pair_features(self.truth, f, self.ok, self.matrix)
            np.testing.assert_allclose(totals[3:5], (east, north))
            self.assertEqual(len(rows), 1)

    def test_axis_convention_on_both_coasts(self) -> None:
        geod = Geod(ellps="GRS80")
        for at in ((305, 265), (318, 1562)):
            x = grid.LEFT + (at[1] + 0.5) * grid.SPACING
            y = grid.TOP - (at[0] + 0.5) * grid.SPACING
            lon, lat = grid.transform().transform(x, y, direction="INVERSE")
            for i, az in enumerate((90, 0)):
                xx, yy = grid.transform().transform(*geod.fwd(lon, lat, az, 3000)[:2])
                np.testing.assert_allclose(
                    d.projection(at)[:, i] * 3,
                    [(xx - x) / grid.SPACING, (y - yy) / grid.SPACING],
                    atol=0.001,
                )

    def test_no_wrap_and_same_valid_area(self) -> None:
        valid = self.ok.copy()
        valid[34:55, 30:49] = False
        mask = self.ok.copy()
        mask[40:45, 35:40] = False
        shift = d.Shift.make(valid, mask, self.matrix)
        yy, xx = np.unravel_index(shift.source, valid.shape)
        self.assertLessEqual(max(yy.max(), xx.max()), 122)
        self.assertGreaterEqual(min(yy.min(), xx.min()), 5)
        self.assertTrue((d.box(valid, 11).ravel()[shift.target] == 121).all())
        self.assertTrue((d.box(mask, 11).ravel()[shift.source] == 121).all())
        with self.assertRaises(ValueError):
            d.Shift.make(self.ok, mask, self.matrix)
        for y, x in ((self.ok, self.ok), (self.ok, np.zeros_like(valid))):
            scores = shift.score(y, x)
            self.assertTrue(np.all(scores == scores[0]))
            self.assertTrue((scores[:, 2:] == 0).all())
        empty = d.Shift.make(~self.ok, self.ok, self.matrix)
        self.assertFalse(empty.score(self.ok, self.ok).any())

    def test_multiple_features_and_unmatched(self) -> None:
        a = self.truth.copy()
        a[6:20, 7:20] = True
        b = self.truth.copy()
        b[85:100, 80:100] = True
        total, rows = d.pair_features(a, b, self.ok, self.matrix, max_km=60)
        np.testing.assert_array_equal(total[:3], [2, 2, 1])
        self.assertEqual(rows[0, 2], 0)
        total, rows = d.pair_features(a, ~self.ok, self.ok, self.matrix)
        self.assertEqual(len(rows), 0)
        np.testing.assert_array_equal(total[:3], [2, 0, 0])
        valid = self.ok.copy()
        valid[51, 66] = False
        total, rows = d.pair_features(a, b, valid, self.matrix)
        self.assertEqual(total[6], 0)

    def test_counts_reproduce_existing_score(self) -> None:
        rng = np.random.default_rng(4)
        y = rng.uniform(5, 24, size=(128, 128))
        y[32:39] = np.nan
        x = rng.uniform(-32, 40, size=(128, 128))
        expected = recount.frame(y, np.stack((x, x)))[0]
        np.testing.assert_allclose(
            d.counts(y >= 20, x >= 20, np.isfinite(y)), expected, rtol=1e-10
        )

    def test_missing_and_nearby(self) -> None:
        x = np.zeros_like(self.ok)
        region = np.zeros_like(x, "u1")
        y = x.copy()
        y[6, [0, 5, 11, 12, 21, 40, 90]] = True
        counts = d.bins(x, y, region)
        self.assertEqual(counts[0, -1], 7)
        x[6, 0] = True
        counts = d.bins(x, y, region)
        np.testing.assert_array_equal(counts[0], [1, 1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(counts.sum(), 7)
        self.assertFalse(d.bins(x, ~self.ok, region).any())

    def test_theoretical_limit(self) -> None:
        z = d.regions(np.array([0, 0.01, 0.5, 1]), np.array([-32, 1.4, 20, 75]))
        np.testing.assert_array_equal(z, [0, 1, 2, 3])


class TimeTest(unittest.TestCase):
    def test_same_direction_for_both_anchors(self) -> None:
        for lag in (-1, 0, 1):
            y = np.zeros((3, 64, 64))
            x = np.zeros_like(y)
            y[:, 2:4] = np.nan
            y[0, -3:] = np.nan
            for i in range(3):
                y[i, 15:30, 20 + i * 9 : 26 + i * 9] = 20
                x[i, 15:30, 20 + (i - lag) * 9 : 26 + (i - lag) * 9] = 20
            scores = d.time_pair(y, x)
            for row in scores:
                self.assertEqual((row[:, 4] / row[:, 5]).argmax(), lag + 1)
                self.assertEqual(len(set(row[:, 0])), 1)
                self.assertAlmostEqual(row[lag + 1, 4] / row[lag + 1, 5], 1.0)
            self.assertLess(scores[1, 1, 0], scores[0, 1, 0])

    def test_symmetric_windows_with_no_time_extrapolation(self) -> None:
        leads = np.arange(13, 59)
        rows = clock_replay.slots(leads)
        self.assertEqual(len(rows), 2 * (40 + 34))
        for i, delta in rows:
            self.assertIn([i, -delta], rows.tolist())
            self.assertGreaterEqual(leads[i] + delta, 13)
            self.assertLessEqual(leads[i] + delta + 2, 60)
        with self.assertRaises(ValueError):
            clock_replay.slots(np.array([12, 40, 58]))
        self.assertEqual(clock_replay.slots(np.array([13, 58])).shape, (0, 2))


class PhaseTest(unittest.TestCase):
    def test_hour_order_and_edges(self) -> None:
        from scripts.fart_storm import phase

        blocks = {i: np.arange(40 + i, 43 + i) for i in (-6, -3, 0, 3, 6)}
        for k in range(3):
            for limit in (3, 6):
                np.testing.assert_array_equal(
                    phase.seq(blocks, k, limit),
                    np.arange(40 + k - limit, 41 + k + limit),
                )
        with self.assertRaises(ValueError):
            phase.seq({-3: blocks[-3], 0: blocks[0]}, 0, 3)
        with self.assertRaises(ValueError):
            phase.seq(blocks, 0, 1)

    def test_one_matching_side_and_empty_tile(self) -> None:
        from scripts.fart_storm import phase

        targets = np.zeros((128, 128), bool)
        targets[0, :5] = True
        x = np.zeros((13, 128, 128), bool)
        x[6, 0, 0] = True
        x[0, 0, [1, 3]] = True
        x[12, 0, [2, 3]] = True
        out = phase.union_counts(targets, x)
        np.testing.assert_array_equal(out[0], [1, 1, 1, 1, 1])
        np.testing.assert_array_equal(out[-1], [5, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            phase.union_counts(targets, x & False)[:, 4], [5, 5, 5, 5]
        )

    def test_displaced_motion_and_reversal(self) -> None:
        from scripts.fart_storm import motion_check as m

        a = np.zeros((128, 128), bool)
        a[41:70, 30:44] = True
        a[53:74, 40:60] = True
        b = np.roll(a, (-5, 18), axis=(0, 1))
        projection = np.diag([1 / 3.0, -1 / 3.0])
        ok = np.ones_like(a)
        ok[:10] = False
        for s, first, last in [(1, a, b), (-1, b, a)]:
            result = m.motion(first, last, ok, projection)
            np.testing.assert_allclose(result[2:4], [s * 54, s * 15])
            self.assertAlmostEqual(result[6], 1.0, 5)
        self.assertTrue(np.isnan(m.motion(a, b, ok & False, projection)[4]))
        self.assertEqual(m.motion(a, a, ok, projection)[4], 0)

    def test_missing_measurements_and_persistence(self) -> None:
        from scripts.fart_storm import motion_check as m

        a = np.array([[True, False, True, False, False]])
        b = np.array([[False, True, True, False, True]])
        use = np.array([[True, True, True, True, False]])
        np.testing.assert_array_equal(
            m.transition(a, b, a, b, use), [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0]
        )
        np.testing.assert_array_equal(
            m.transition(a, b, a, a, use), [1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0]
        )


class SteeringTest(unittest.TestCase):
    def test_grid_rotation_and_clipping(self) -> None:
        from scripts.fart_storm import steering

        v = np.broadcast_to(np.array([37, 8], "f"), (128, 128, 2))
        at = (427, 1580)
        fields = steering.deltas(v, at)
        self.assertEqual(fields[0, 64, 64, 0], 12)
        self.assertLess(fields[0, 64, 64, 1], 0)
        self.assertGreater(fields[2, 64, 64, 0], 12)
        self.assertFalse(fields[-1].any())
        np.testing.assert_allclose(
            fields[3, 64, 64], d.projection(at) @ (1.852 * v[0, 0]), rtol=1e-5
        )

    def test_spin_restored_and_no_change_when_wind_calm(self) -> None:
        from scripts.fart_storm import steering, weather

        site, t = "ABR", 486166
        initial = np.random.default_rng(21).normal(size=(4, 51, 51, 2)).astype("f")
        a = weather.sequence_run.spin(site, t, initial)
        motion = [np.zeros((128, 128, 2), "f") for _ in range(2)]
        inputs = [a.field.copy()]
        for v in motion:
            weather.sequence_run.advect(a, v)
            inputs.append(a.field.copy())
        original = np.stack(inputs)
        fields, stats = steering.advance(t, site, 42, (277, 877), original, motion)
        self.assertTrue((fields == original).all())
        self.assertFalse(np.any(stats))
        original[1] += 1
        with self.assertRaises(ValueError):
            steering.advance(t, site, 42, (277, 877), original, motion)


class RecountTest(unittest.TestCase):
    def test_keep_one_closest_gauge_per_station_hour(self) -> None:
        from scripts.fart_storm import gauge_check as g

        rows = np.zeros((5, len(g.COLS)))
        rows[:, :3] = [[26, 4, 1], [26, 4, 2], [26, 5, 1], [28, 4, 3], [28, 4, 0]]
        rows[:, -1] = [7, 1, 3, 2, 2]
        kept = g.closest(rows)
        np.testing.assert_array_equal(kept, rows[[1, 2, 4]])
        self.assertEqual(len(g.closest(rows[:0])), 0)

    def test_rank_does_not_borrow_missing_coverage(self) -> None:
        from scripts.fart_storm import upstream

        ok = np.ones((2, 4, 4), bool)
        ok[0, :, 3] = False
        values = np.zeros((3, 2, 4, 4))
        values[0, 0, 1] = 27
        values[1, 0, :, 3] = 99
        values[1, 1] = 20
        masks, budget = upstream.rank(values, ok, 75)
        np.testing.assert_array_equal(budget, [3, 0])
        self.assertFalse(np.any(masks & ~ok))
        self.assertEqual(masks[0, 1, 0].sum(), 3)
        self.assertEqual(masks[1, 1, 1].sum(), 3)
        np.testing.assert_array_equal(upstream.rank(values, ok, 75)[0], masks)
        with self.assertRaises(ValueError):
            upstream.top(np.array([np.nan]), 1, np.random.default_rng(5))

    def test_texture_vote_conserves_issued_area(self) -> None:
        from scripts.fart_storm import texture_score

        y = np.zeros((1, 3, 128, 128), "f")
        y[:, :, :, 113:] = np.nan
        y[:, :, 26:42, 33:49] = 21
        base = np.nan_to_num(np.roll(y, 6, axis=-1))
        draws = np.zeros((4, 2, *y.shape), bool)
        draws[0, 0] = base >= 20
        draws[1:] = y >= 20
        result = texture_score.score({"base": base, "lead": [37], "y": y}, draws, 27)
        np.testing.assert_array_equal(result["lead"], [37, 38, 39])
        np.testing.assert_array_equal(
            result["original"][:, 2], result["coverage"][:, 2]
        )
        self.assertTrue(np.all(result["coverage"][:, 3] > result["original"][:, 3]))
        self.assertTrue(np.all(result["overlap"][:, 0] == 16 * 16))

    def test_date_held_out_changes_the_shift(self) -> None:
        from scripts.fart_storm import placement_report as report

        curves = np.array([[[1, 2], [2, 2]], [[2, 2], [0, 2]]], "d")
        summary = report.leave_out(curves)
        self.assertEqual(summary["offsets"], [d.POSITIONS[0], d.POSITIONS[1]])
        np.testing.assert_allclose(summary["score"], [0.75, 0.25])
        self.assertEqual(report.best(np.zeros((2, 2))), 0)

    def test_viewer_masks_and_thresholds(self) -> None:
        import base64

        from scripts.fart_storm import placement_view as view

        a = np.full((128, 128), np.nan)
        a[73, :5] = [-32, 4.99, 19.99, 20.0, 35.0]
        values = view.values(a)
        np.testing.assert_array_equal(values[73, :6], [0, 9, 39, 40, 70, 255])
        pairs = np.frombuffer(
            base64.b64decode(view.encode(values)), dtype="u1"
        ).reshape(-1, 2)
        self.assertTrue((pairs[:, 1] > 0).all())
        np.testing.assert_array_equal(
            np.repeat(pairs[:, 0], pairs[:, 1]), values.ravel()
        )
