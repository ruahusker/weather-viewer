"""Regression checks for private, pre-generation national physics experiments."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.fart_analysis import (
    moist_air,
    moist_air_check,
    moist_anomaly,
    moist_audit,
    moist_context,
    moist_limits,
    moist_power,
    moist_reserve,
    moist_sensitivity,
    moist_storm,
    moist_timing,
    moist_weights,
)
from scripts.fart_analysis import moist_delivery as transport
from scripts.fart_analysis import moist_location as signal
from scripts.fart_analysis import moist_nearby as nearby
from scripts.fart_analysis.calendar import digest
from scripts.fart_scorecard import placement


class IndependentRecount(unittest.TestCase):
    def test_neighborhood_boundary_and_missing_radar(self) -> None:
        y = np.zeros((11, 11))
        y[0, :] = np.nan
        y[1, 0] = np.nan
        y[5, 5] = 20
        p = np.zeros((2, 11, 11))
        p[:, 0, :] = 40
        p[:, 5, 5] = 20
        p[1, 5, 6] = 20
        # Exactly 109 measured pixels, including the box omitting the missing row.
        r = moist_audit.counts(y, p)
        np.testing.assert_array_equal(r[:, :4], [[109, 1, 1, 0], [109, 1, 1, 1]])
        np.testing.assert_allclose(r[:, 4] / r[:, 5], [1, 0.8])
        y[4, 1] = np.nan
        np.testing.assert_array_equal(moist_audit.counts(y, p)[:, 4:], 0)

    def test_transitions_require_shared_hits_and_both_scans(self) -> None:
        y0 = np.array([20, 35, 20, 20, 0, np.nan])
        y1 = np.array([0, 20, 0, np.nan, 0, 0])
        p0 = np.full((3, 6), 20)
        p0[1, 2] = 0
        p1 = np.full_like(p0, 20)
        p1[1, 0] = 0
        p1[2, 1] = 0
        np.testing.assert_array_equal(
            moist_audit.transitions(y0, y1, p0, p1),
            [[[1, 1, 0], [1, 1, 1]], [[2, 2, 2], [1, 1, 0]]],
        )


class Delivery(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = np.ones((33, 33), bool)
        self.grid[:6] = False
        for setter in (
            patch.object(transport.grid, "mask", return_value=self.grid),
            patch.object(transport.grid, "HEIGHT", 33),
            patch.object(transport.grid, "WIDTH", 33),
        ):
            setter.start()
            self.addCleanup(setter.stop)

    def test_preserve_weather_and_edges(self) -> None:
        for step in (2, 4):
            mask = self.grid[step // 2 :: step, step // 2 :: step]
            x = np.full((int(mask.sum()), 10), 3.0, "f")
            v = transport.centers(x, step * 3)
            good = v[..., -1] > 0
            self.assertTrue(np.all(v[good, :-1] == 3.0))
            self.assertTrue(np.all(v[~self.grid[transport.TARGET]] == 0))
            self.assertTrue(np.all(v[..., -1] <= 1))

    def test_independent_issue_and_hash_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            z = np.ones((7, 7, 11), "f")
            z[0] = 0
            np.savez(path, issue=transport.LAUNCH, lead=13, id="packet", fields=z)
            self.assertTrue(
                np.array_equal(transport.packet(path, digest(path), "packet", 13), z)
            )
            for h, sig, pin in (
                (17, "packet", digest(path)),
                (13, "different", digest(path)),
                (13, "packet", "bad"),
            ):
                with self.assertRaises(ValueError):
                    transport.packet(path, pin, sig, h)
            np.savez(path, issue=transport.LAUNCH - 1, lead=13, id="packet", fields=z)
            with self.assertRaises(ValueError):
                transport.packet(path, digest(path), "packet", 13)

    def test_incomplete_weather(self) -> None:
        z = np.ones((7, 7, 11), "f")
        z[0] = 0
        z[5, 5, 6] = -2.0  # pressure can decrease
        transport.guard(z)
        for k, v in ((1, -0.01), (10, 1.02), (0, np.nan), (10, 0)):
            dup = z.copy()
            dup[5, 5, k] = v
            with self.assertRaises(ValueError):
                transport.guard(dup)

    def test_radar_cutout_uses_exact_global_centers(self) -> None:
        x = np.ones((40, 40, 11), "f")
        x[17, 16, 3] = 4.0
        with patch.object(moist_sensitivity, "center", return_value=(87, 82)):
            self.assertEqual(moist_sensitivity.patch(x, "test")[12, 12, 3], 4.0)
            x[17, 16, -1] = 0.7
            with self.assertRaises(ValueError):
                moist_sensitivity.patch(x, "test")
        with (
            patch.object(moist_sensitivity, "center", return_value=(86, 82)),
            self.assertRaises(ValueError),
        ):
            moist_sensitivity.patch(x, "test")


class Pressure(unittest.TestCase):
    def test_ignore_buried_levels_and_rotate(self) -> None:
        mass = np.array([765, 475], dtype="f")
        v = np.broadcast_to(np.array([297, 0.005, 6.0, 3.0], "f"), (2, 12, 4))
        # Coefficients give (col, row) per unit east, then per unit north.
        rot = np.array([[1, 0, 0, 1], [0, 1, -1, 0]], "f")
        x, ok = moist_air.isobars(mass, v, rot)
        self.assertFalse(np.any(ok[1, moist_air.LEVELS >= 725]))
        self.assertTrue(ok[0, moist_air.LEVELS == 850].all())
        np.testing.assert_allclose(x[0, :, 2], 6.0, atol=1e-5)
        np.testing.assert_allclose(x[1, :, 2], 3.0, atol=1e-5)
        np.testing.assert_allclose(x[1, :, 3], -6.0, atol=1e-5)
        self.assertTrue(np.all((x[..., 1] >= 0) & (x[..., 1] <= 100)))
        with self.assertRaises(ValueError):
            moist_air.isobars(mass, v, np.zeros_like(rot))

    def test_wind_uses_vector_rmse_and_paired_only(self) -> None:
        z = np.array([[1, 4, 9], [9, 16, 25]], dtype="d")[:, None, None, None, :]
        keep = np.ones(z.shape[:-1], bool)
        draws = np.array([[1, 1], [2, 0], [0, 2]])
        stats = moist_air_check.differences(z, keep, draws, True)
        self.assertEqual(stats["n"], 2)
        np.testing.assert_allclose(stats["scores"], np.sqrt([5, 10, 17]))
        z[0, ..., 1] = np.nan
        with self.assertRaises(ValueError):
            moist_air_check.differences(z, keep, draws, False)


class SpatialSignal(unittest.TestCase):
    def test_regional_and_local_skill_can_have_opposite_signs(self) -> None:
        x = np.array([[[1, 2]], [[10, 11]]], "f")
        y = x[:, :, ::-1]
        w = np.ones_like(y)
        regional, local = signal.pieces(x, y, w)
        self.assertAlmostEqual(signal.correlation(regional.sum(0)), 1)
        self.assertAlmostEqual(signal.correlation(local.sum(0)), -1)
        with self.assertRaises(ValueError):
            signal.pieces(x, y, -w)

    def test_disk_radius_and_radar_exclusion(self) -> None:
        y = np.zeros((128, 128), "f")
        y[64, 74] = 20
        y[64, 75] = 45
        a = nearby.event(y)
        np.testing.assert_array_equal(a[12, 12], [1, 0, 1])
        self.assertEqual(a[0, 0, 2], 0)
        y[64, 64] = np.nan
        self.assertEqual(nearby.event(y)[12, 12, 2], 0)
        y[64, 64] = 0
        y[55:61, 60:68] = np.nan
        self.assertEqual(nearby.event(y)[12, 12, 2], 0)
        y[:] = np.nan
        self.assertFalse(nearby.event(y).any())

    def test_probability_uses_own_fold_only_for_verification(self) -> None:
        n = 48
        a = {
            "group": np.repeat(np.arange(24), 2),
            "valid": np.arange(n),
            "lead": np.tile([18, 48], 24),
            "y": np.zeros((n, 1, 1, 3), "f"),
        }
        a["y"][..., 2] = 1
        a["y"][a["group"] % 3 == 0, ..., :2] = 1
        p = nearby.frequency(a)
        self.assertTrue(np.all(p[a["group"] % 3 == 0] == 0.0))
        self.assertTrue(np.all(p[a["group"] % 3 == 1] == 0.5))
        scores = nearby.score(a, np.repeat(p[..., None, :], 4, axis=-2))
        self.assertEqual(scores["F36-60"]["centers"], 24)
        self.assertEqual(
            scores["F13-35"]["change"]["moist minus columns"][0], [0, 0, 0]
        )
        a["valid"][2] = 0
        with self.assertRaises(ValueError):
            nearby.frequency(a)

    def test_map_reference_has_no_missing_echo_assumption(self) -> None:
        y = np.zeros((128, 128), "f")
        y[64, 74] = 38
        keep = np.ones_like(y, bool)
        x, mask = nearby.features(y, keep, 15)
        np.testing.assert_array_equal(x[12, 12, 7:9], [1, 1])
        self.assertEqual(mask.sum(), 441)
        keep[64, 74] = False
        x, mask = nearby.features(y, keep, 15)
        self.assertFalse(mask[12, 12])
        self.assertFalse(x[12, 12].any())
        with self.assertRaises(ValueError):
            nearby.features(y[:14], keep, 15)

    def test_coverage_on_common_reference(self) -> None:
        pos = np.array([[200, 100]])
        y = np.zeros((1, 128, 128), "f")
        y[0, 32:37, 19:25] = 40.0
        y[0, 0, 0] = np.nan
        pair = np.zeros((1, 2, 128, 128), "f")
        pair[:, 1] = np.nan_to_num(y)
        row, col = np.indices((128, 128))
        ok = np.ones((128, 128), bool)
        with patch.object(
            placement.offline,
            "locations",
            return_value=(row, col, ok, np.zeros_like(row)),
        ):
            stats = placement.shared(pos, y, pair, pair[0, 1])
            self.assertTrue(np.all(stats["scores"][..., 0] == 128 * 128 - 1))
            np.testing.assert_array_equal(stats["scores"][:, 1], stats["scores"][:, 2])
            np.testing.assert_array_equal(
                stats["objects"][:, 1], stats["objects"][:, 2]
            )
            ok[32, 20] = False
            with self.assertRaises(ValueError):
                placement.shared(pos, y, pair, pair[0, 1])
        with self.assertRaises(ValueError):
            placement.check_path(Path("moist/placement-v2"))


class Controls(unittest.TestCase):
    def test_time_and_place_need_no_radar(self) -> None:
        v = moist_context.coordinates("TWX", 485826 + 42, 42)
        self.assertEqual(v.shape, (25, 25, 12))
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue(np.all(np.diff(v[12, :, 0]) > 0))
        self.assertTrue(np.all(np.diff(v[:, 12, 1]) < 0))
        self.assertEqual(v[12, 12, -1], 0.25)
        x = np.ones((*v.shape[:2], 52), "f2")
        r = np.full((*v.shape[:2], 11), -2.0, "f2")
        for name in moist_context.MODES:
            z = moist_context.predictors(x, r, v, name)
            np.testing.assert_array_equal(v, z[..., 40:])
            if name != "time_place_map":
                np.testing.assert_array_equal(
                    z, moist_context.predictors(x, r * 5, v, name)
                )
            if name.startswith("time_place"):
                np.testing.assert_array_equal(
                    z, moist_context.predictors(x * 5, r, v, name)
                )
            if name == "atmosphere":
                self.assertFalse(z[..., 12:17].any())
                self.assertTrue(z[..., 17].all())

    def test_no_multiple_votes_per_valid_scan(self) -> None:
        use = moist_context.unique(
            np.array(["a", "a", "b", "a", "a"]),
            np.array([100, 100, 100, 101, 101]),
            np.array([20, 26, 28, 20, 30]),
            np.array([1, 1, 1, 1, 0], bool),
        )
        np.testing.assert_array_equal(use, [0, 1, 1, 1, 0])

    def test_anomaly_gates_and_physics(self) -> None:
        h = np.array([13, 15, 18, 21, 40, 54])
        x = np.broadcast_to(np.array([0.2, 0.7, 0.8], "f"), (len(h), 25, 25, 3)).copy()
        z = np.zeros((*x.shape[:-1], 11), "f")
        z[..., -1] = 1
        g = moist_anomaly.gain(x, z, h)
        self.assertEqual(abs(g[:2]).max(), 0.0)
        self.assertTrue(0 < g[2, 1, 2, 0] < g[3, 1, 2, 0] <= 0.25)
        self.assertTrue(np.all(g[2:, ..., 0] > g[2:, ..., 1]))
        z[..., 3] = 0.1
        np.testing.assert_allclose(moist_anomaly.gain(x, z, h)[..., 1], g[..., 0])
        x[..., 1] = 0.1
        self.assertFalse(moist_anomaly.gain(x, z, h).any())
        x[..., :] = [0.5, 0.1, 0.05]
        self.assertTrue(np.all(moist_anomaly.gain(x, z, h)[2:] < 0))
        z[1, 0, 0, -1] = 0
        with self.assertRaises(ValueError):
            moist_anomaly.gain(x, z, h)

    def test_strong_core_protection_and_limits(self) -> None:
        ref = np.full((128, 128), -32, "f")
        ref[20:80, 20:80] = 27
        ref[39:60, 39:60] = 39
        ref[12, 14] = 34.999
        z = np.full_like(ref, 40)
        target = np.full_like(ref, 0.07)
        ok = np.ones_like(ref, bool)
        safe, limited = moist_limits.blend(ref, z, target, ok, 38)
        for trial in (safe, limited):
            np.testing.assert_array_equal(trial >= 35, ref >= 35)
            np.testing.assert_array_equal(trial[ref >= 35], ref[ref >= 35])
        self.assertEqual(limited[30, 30], ref[30, 30])
        self.assertGreater(safe[30, 30], ref[30, 30])
        self.assertGreater(limited[101, 101], 20)
        with self.assertRaises(ValueError):
            moist_limits.blend(ref, z, target, ok, 15)
        for h in (13, 15, 60):
            for v in moist_limits.blend(ref, ref, target, ok, h):
                np.testing.assert_array_equal(v, ref)

    def test_overlap_bounds_use_finished_slots(self) -> None:
        times = np.arange(61, dtype="d") * 10
        times[9], times[11] = times[11], times[9]
        lo, hi = moist_timing.windows(times)
        self.assertEqual(lo[0], 100)
        self.assertEqual(hi[0], 130)
        self.assertEqual(lo[-1], 570)
        runs = {"a": {"reflectivity_after_air": times.tolist()}}
        evenly = np.arange(1, 61) * 10
        row = moist_timing.compare(runs, evenly, 0.0, 0.0, 0.0)["a"]
        self.assertEqual(row["ready_by_lower_bound"], 0)
        self.assertEqual(row["later_than_upper_bound"], 0)
        row = moist_timing.compare(runs, evenly, 10.0, 1.0, 0.1)["a"]
        self.assertEqual(row["later_than_upper_bound"], 48)
        times[56] = np.nan
        with self.assertRaises(ValueError):
            moist_timing.windows(times)


class ProtectedMembers(unittest.TestCase):
    def test_power_instead_of_dbz_average(self) -> None:
        baseline = np.array([[-32.0, 20, 35, -32, 34.999]], "f")
        proposal = np.array([[30, 30, 35, 30, 34.999]], "f")
        weight = np.array([[0.1, 0.5, 1, 0, 1]], "f")
        mask = np.ones_like(baseline, bool)
        z = moist_power.mixture(baseline, proposal, weight, mask, 42)
        np.testing.assert_allclose(
            z, [[20, 10 * np.log10(550), 35, -32, 34.999]], atol=1e-4
        )
        with self.assertRaises(ValueError):
            moist_power.mixture(baseline, proposal, weight, mask, 14)
        with self.assertRaises(ValueError):
            moist_power.mixture(baseline, proposal, weight * 2, mask, 21)

    def test_local_odds_require_two_wet_forecasts(self) -> None:
        z = np.array(
            [[0.2, 0.65, 0.7], [0.2, 0.6, 0.06], [0.5, 0.5, 0.5], [0.2, 0.8, 0.5]]
        )
        c = moist_reserve.condition(z)
        np.testing.assert_allclose(c, [1.0, 0.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            moist_reserve.condition(z + 2)

    def test_dry_adjustment_preserves_early_and_core(self) -> None:
        x = np.full((3, 128, 128), 21.0, "f")
        x[:, 33:42, 11:18] = 42.0
        v = np.ones_like(x[0])
        keep = v.astype(bool)
        original = x.copy()
        early = moist_storm.fade(x, v, 0 * v, keep, 15)
        np.testing.assert_array_equal(early, original)
        z = moist_storm.fade(x, v, 0 * v, keep, 24)
        self.assertEqual(z[2, 34, 16], 42.0)
        self.assertLess(z[2, 0, 0], 20.0)
        np.testing.assert_array_equal(z[0], x[0])
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(moist_storm.fade(x, v, v, keep, 24), x)
        np.testing.assert_array_equal(moist_storm.fade(x, 0 * v, 0 * v, keep, 24), x)

    def test_zero_risk_reserve(self) -> None:
        raw = np.full((3, 128, 128), -32.0, "f")
        raw[1:, 15:66, 11:43] = 25.0
        risk = np.zeros((25, 25, 3), "f")
        ratio = np.ones((25, 25, 2, 2), "f")
        coarse = np.ones((25, 25), bool)
        mask = np.ones((128, 128), bool)
        out = moist_reserve.blend(raw, risk, ratio, coarse, mask, 40)
        self.assertTrue(np.all(out == -32))
        risk[...] = [0.1, 0.8, 0.8]
        early = moist_reserve.blend(raw, risk, ratio, coarse, mask, 14)
        self.assertTrue(np.all(early == -32))
        wet = moist_reserve.blend(raw, risk, ratio, coarse, mask, 40)
        self.assertTrue(np.any(wet[2] >= 20))
        self.assertFalse(np.any(wet[2] >= 35))


class FieldWeights(unittest.TestCase):
    def test_distinct_increment_and_bias(self) -> None:
        d = np.arange(-5, 6, dtype="d")[:, None]
        ref = np.full_like(d, 40.0)
        y = ref + 2 + 0.5 * d
        gain, shift = moist_weights.fit(y, ref, d, "humidity_points", "joint")
        self.assertEqual(gain, 0.5)
        np.testing.assert_array_equal(shift, [2.0])
        gain, shift = moist_weights.fit(y, ref, d, "humidity_points", "bias_only")
        self.assertEqual(gain, 0.0)
        np.testing.assert_array_equal(shift, [2.0])
        vector = np.concatenate((d, -d), axis=-1)
        r = np.zeros_like(vector)
        v = 0.25 * vector + [2.0, -3.0]
        gain, shift = moist_weights.fit(v, r, vector, "vector_wind_ms", "joint")
        self.assertEqual(gain, 0.25)
        np.testing.assert_allclose(shift, [2.0, -3.0])

    def test_unique_flight_dates(self) -> None:
        moments = np.array([482202, 482522, 482950, 483286, 483602, 483958])
        for k in range(3):
            train, test = moist_weights.fold(moments, k)
            self.assertEqual(test.sum(), 2)
            self.assertFalse((train & test).any())
        with self.assertRaises(ValueError):
            moist_weights.fold(np.array([482202, 482202]), 0)
        with self.assertRaises(ValueError):
            moist_weights.fold(np.array([482202, 482226]), 0)
