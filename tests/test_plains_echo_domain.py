"""Tests for the simulated radar domain, issue-time features and verification."""

import hashlib
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains import echo_background as model
from pipeline.plains import echo_blend as blend
from pipeline.plains import (
    echo_domain,
    echo_examples,
    echo_holdout,
    echo_metrics,
    echo_reliability,
    echo_satellite,
    echo_scores,
    echo_verify,
    radar_history,
    storm_spatial,
    train_echo_background,
)
from pipeline.plains import echo_environment as env
from pipeline.plains import echo_full_disk as disk
from pipeline.plains import storm_features as storm


class SatelliteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.issue = datetime(2026, 1, 1, tzinfo=UTC)
        self.keys = []
        self.ends = []
        for age in (22, 2):
            end = self.issue - timedelta(minutes=age)
            start = end - timedelta(minutes=9)
            for band in ("13", "09"):
                self.ends.append(end.timestamp())
                self.keys.append(
                    f"ABI-L2-CMIPF/{start:%Y/%j/%H}/OR_ABI-L2-CMIPF-M6C{band}_G19_"
                    f"s{start:%Y%j%H%M%S}0_e{end:%Y%j%H%M%S}0_c{end:%Y%j%H%M%S}9.nc"
                )

    def test_pair_across_new_year_rejects_missing_band_and_late_file(self) -> None:
        self.assertEqual(
            disk.select(self.keys[::-1], self.issue), [tuple(self.keys[:2]), tuple(self.keys[2:])]
        )
        self.assertFalse(disk.select(self.keys[1:], self.issue))
        self.keys[-1] = self.keys[-1].split("_c")[0] + f"_c{self.issue:%Y%j%H%M%S}1.nc"
        self.assertFalse(disk.select(self.keys, self.issue))
        self.assertFalse(disk.select(self.keys, self.issue + timedelta(hours=1)))

    def test_archive_rejects_post_launch_and_channel_reversal(self) -> None:
        issue = int(self.issue.timestamp() / 3600)
        stamps = np.roll(self.ends, 2)
        names = np.roll(self.keys, 2)
        echo_satellite.check_times(issue, stamps, names)
        for bad in (names[::-1], np.roll(names, 2)):
            with self.assertRaises(ValueError):
                echo_satellite.check_times(issue, stamps, bad)
        names[0] = names[0].split("_c")[0] + f"_c{self.issue:%Y%j%H%M%S}1.nc"
        with self.assertRaises(ValueError):
            echo_satellite.check_times(issue, stamps, names)

    def test_fill_preserves_interior_and_missing_both(self) -> None:
        local = np.full((2, 2, 5, 100), -20.0, dtype="f")
        wide = np.full_like(local, -10)
        local[..., :30] = np.nan
        wide[..., 0] = np.nan
        joined = disk.merge(local, wide)
        self.assertTrue(np.isnan(joined[..., 0]).all())
        np.testing.assert_equal(joined[..., 1:30], -10)
        np.testing.assert_equal(joined[..., 60:], -20)
        self.assertLess(np.abs(np.diff(joined[..., 1:], axis=-1)).max(), 0.6)

    def test_constant_motion_tracks_three_steps_per_hour_without_blurring(self) -> None:
        sky = np.full((2, 256, 256), -30, np.float32)
        sky[0, 128, 128] = -70
        motion = np.zeros((128, 128, 2), np.float32)
        motion[..., 0] = -1
        with patch.object(env, "_flow", return_value=motion):
            scene = env.Clouds(sky, sky, 20)
        for h in (1, 6, 12):
            pos = np.array([[128 + 3 * h, 128], [130 + 3 * h, 128]], "f")
            found = scene.source(pos, h)
            np.testing.assert_allclose(found, [[128, 128], [130, 128]], atol=0.001)
            np.testing.assert_allclose(scene.features(pos, h)[:, env.SKY], [-2, -0.4])
        with self.assertRaises(ValueError):
            scene.source(pos, 13)

    def test_missing_scans_never_encode_a_cold_cloud(self) -> None:
        sky = np.full((2, 96, 96), np.nan, np.float32)
        x = env.Clouds(sky, sky, 20)
        np.testing.assert_equal(x.features(np.array([[20, 25]], "f"), 1), 0)
        self.assertIsNone(echo_domain.observe(SimpleNamespace(previous=None, latest=None), None))
        with self.assertRaises(ValueError):
            env.Clouds(sky, sky, 2)


class ReliabilityTests(unittest.TestCase):
    def test_shared_encoder_matches_two_independent_passes(self) -> None:
        net = model.Background().eval()
        sample = np.random.default_rng(32).normal(size=(32, env.CHANNELS)).astype("f")
        sample[:, [env.AIR + env.SKY - 1, -1]] = 1
        joint, station = model.paired([net], sample)
        np.testing.assert_equal(joint, model.predict([net], sample))
        plain = sample.copy()
        plain[:, env.AIR :] = 0
        np.testing.assert_equal(station, model.predict([net], plain))
        w = np.array([0, 0.45, 1], "f")
        result = model.predict([net], sample, response=w)
        np.testing.assert_equal(result[:, 0], station[:, 0])
        np.testing.assert_equal(result[:, 2], joint[:, 2])
        self.assertTrue((np.diff(result, axis=2) <= 0).all())
        np.testing.assert_equal(station, model.predict([net], plain, response=w))
        with self.assertRaises(ValueError):
            model.predict([net], sample, response=w * 2)
        with self.assertRaises(ValueError):
            model.predict([net], sample, response=w, offshore=True)

    def test_terms_match_exact_error_with_missing_targets(self) -> None:
        y = np.array([[40, np.nan, 0], [28, 0, 12], [0, 30, 50]], "f")
        a = np.full((*y.shape, 11), 0.6, "d")
        b = np.full_like(a, 0.2)
        n, d, base = echo_reliability.terms(y, a, b).T
        for w in (0, 0.6, 1):
            p = 0.2 + 0.4 * w
            truth = y[..., None] >= echo_reliability.THRESHOLDS
            loss = (truth - p) ** 2 * np.isfinite(y[..., None]) * echo_reliability.IMPORTANCE
            np.testing.assert_allclose(base + w * (w * d - 2 * n), loss.sum((0, 2)))

    def test_estimator_preserves_constant_and_empty_information(self) -> None:
        stats = np.ones((52, 12, 3, 3))
        stats[:, :, 0, 0] = 0.35
        stats[:, :, 1, :2] = 0
        stats[:, :, 2, 0] = np.linspace(1, -0.1, 12)
        result = echo_reliability.estimate(stats)
        np.testing.assert_allclose(result[:, 0], 0.35)
        np.testing.assert_equal(result[:, 1], 0)
        self.assertGreater(result[0, 2], result[-1, 2])
        self.assertTrue((np.diff(result, axis=0) <= 0).all())
        self.assertGreater(echo_reliability.diagnostics(stats)["adjusted_skill"][0], 0)
        with TemporaryDirectory() as d:
            path = Path(d)
            np.save(path / "response.npy", result)
            np.testing.assert_equal(model.read_response(path), result)
            np.save(path / "response.npy", result[::-1])
            with self.assertRaises(ValueError):
                model.read_response(path)

    def test_calibration_rejects_future_or_earlier_cases(self) -> None:
        for year in (2024, 2026):
            issue = int(datetime(year, 1, 1, tzinfo=UTC).timestamp() / 3600)
            case = {"h": 2, "day": year * 10000 + 101, "issue": issue}
            with self.assertRaisesRegex(ValueError, "2025"):
                echo_reliability.fit([], [case])

    def test_midnight_launch_is_keyed_by_its_selection_day(self) -> None:
        d, t, h = next(
            (d, t, h)
            for d, t, h in echo_reliability.schedule()
            if 20250101 <= d < 20260101 and t % 24 == 0
        )
        case = {"h": h, "day": d, "issue": t, "x": []}
        with self.assertRaisesRegex(ValueError, "full development year"):
            echo_reliability.fit([], [case])
        with self.assertRaisesRegex(ValueError, "2025"):
            echo_reliability.fit([], [dict(case, issue=t - 24)])


class EchoIndependenceTests(unittest.TestCase):
    def test_air_extraction_ignores_radar_history_and_tracking(self) -> None:
        raw = np.full((3, storm.CHANNELS), np.nan, "f")
        n = storm.RADAR_CHANNELS * 2
        raw[:, n : n + storm.WEATHER_CHANNELS] = 4
        a = echo_examples.station_inputs(raw)
        np.testing.assert_equal(a, 4)
        air = env.features(a, 6, None)
        self.assertEqual(air.shape, (3, env.CHANNELS))
        np.testing.assert_equal(air[:, env.AIR :], 0)
        np.testing.assert_equal(model.support(air), 0)
        with self.assertRaises(ValueError):
            echo_examples.station_inputs(raw[:, 1:])
        raw[0, n] = np.nan
        with self.assertRaises(ValueError):
            echo_examples.station_inputs(raw)

    def test_no_station_values_in_offshore_branch(self) -> None:
        net = model.Background().eval()
        sample = torch.zeros(2, env.CHANNELS)
        sample[0, : env.AIR - 6] = 12
        with torch.no_grad():
            out = net.from_clouds(sample)
            torch.testing.assert_close(out[0], out[1])
            air = net(sample)
            sample[:, env.AIR] = 3
            torch.testing.assert_close(air, net(sample))

    def test_blind_period_cannot_be_used_for_selection_or_training(self) -> None:
        self.assertEqual(echo_examples.section(20241231), "train")
        self.assertEqual(echo_examples.section(20251231), "development")
        self.assertEqual(echo_examples.section(20260101), "check")
        self.assertEqual(len(set(echo_examples.COAST)), 14)
        self.assertTrue(set(echo_examples.EAST) < set(echo_examples.COAST))
        with self.assertRaises(ValueError):
            train_echo_background.read("check", False)
        with self.assertRaises(ValueError):
            train_echo_background.read("holdout", False)
        with self.assertRaises(ValueError):
            next(echo_scores.cases("holdout", {}, pilot=True))
        with self.assertRaises(ValueError):
            train_echo_background.read("challenge", False)
        with self.assertRaises(ValueError):
            next(echo_scores.cases("challenge", {}, pilot=True))
        with self.assertRaises(ValueError):
            echo_examples.sources(20250401, expanded=True)

    @unittest.skipUnless(echo_holdout.NATIONAL, "Needs the national site catalog")
    def test_pooled_launch_times_and_verifying_locations_are_reserved(self) -> None:
        seen, prior, booked = {}, {}, {}
        old = storm_spatial.calendar("check")
        for day, t, h in old:
            sites = [radar_history.chosen_site(day), *storm_spatial.sites(day)]
            booked[day] = {t}
            prior[day] = sites
            seen.setdefault(day.toordinal() * 24 + t + h, []).extend(sites)
        for day, t, h, sites in echo_holdout.calendar("v1"):
            booked[day].add(t)
            prior[day].extend(sites)
            seen.setdefault(day.toordinal() * 24 + t + h, []).extend(sites)
        other = {d: [] for d in booked}
        times = {}
        for sample in echo_holdout.PAIRED:
            digest = hashlib.sha256(echo_holdout.roster(sample).encode()).hexdigest()
            self.assertEqual(digest, echo_verify.POOLED_ROSTERS[sample])
            self.assertEqual(len(echo_holdout.calendar(sample)), 347)
            for day, launch, h, sites in echo_holdout.calendar(sample):
                self.assertNotIn(launch, booked[day])
                self.assertEqual(len(sites), 4)
                if day in times:
                    self.assertEqual(launch - times[day], 12)
                times[day] = launch
                same = seen.setdefault(day.toordinal() * 24 + launch + h, [])
                for station in sites:
                    distance = storm_spatial.separation
                    self.assertTrue(all(distance(station, s) >= 320 for s in prior[day] + same))
                    self.assertTrue(all(distance(station, s) >= 480 for s in other[day]))
                    other[day].append(station)
                same.extend(sites)
        self.assertTrue(all(len(k) == 8 for k in other.values()))

    @unittest.skipUnless(echo_holdout.NATIONAL, "Needs the national site catalog")
    def test_recheck_is_fixed_and_separated_in_time_and_space(self) -> None:
        old = {day: t for day, t, _ in storm_spatial.calendar("check")}
        self.assertEqual(len(echo_holdout.calendar()), 347)
        self.assertEqual(
            hashlib.sha256(echo_holdout.roster().encode()).hexdigest(), echo_verify.ROSTER
        )
        for day, launch, lead, sites in echo_holdout.calendar():
            self.assertEqual(abs(old[day] - launch), 11)
            self.assertIn(lead, storm.STORM_LEADS)
            prior = [radar_history.chosen_site(day), *storm_spatial.sites(day)]
            self.assertEqual(len(sites), 6)
            for site in sites:
                self.assertGreaterEqual(min(storm_spatial.separation(site, s) for s in prior), 480)
                prior.append(site)

    def test_new_evaluation_requires_the_original_selection(self) -> None:
        with TemporaryDirectory() as name:
            folder = Path(name)
            hashes = []
            for f in echo_scores.FROZEN:
                (folder / f).write_bytes(f.encode())
                hashes.append(f"{hashlib.sha256(f.encode()).hexdigest()}  {f}\n")
            (folder / "before-check.sha256").write_text("".join(hashes))
            self.assertEqual(len(echo_scores.receipt(folder)), 64)
            (folder / "cutoffs.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                echo_scores.receipt(folder)

    def test_missing_radar_results_can_still_have_storms(self) -> None:
        sky = np.array([[26, 25, 21], [-32, -32, -32], [25, 40, 18]], "f")
        for h in storm.STORM_LEADS:
            v = blend.mix(np.full_like(sky, np.nan), sky, np.zeros_like(sky), h)
            np.testing.assert_allclose(v[:2], sky[:2])
            self.assertLessEqual(v[2, 1], v[2, 0])
        with self.assertRaises(ValueError):
            blend.mix(sky, sky, np.ones_like(sky) * np.nan, 1)
        with self.assertRaises(ValueError):
            blend.mix(sky, sky, np.ones_like(sky), 0)
        with self.assertRaises(ValueError):
            blend.mix(sky, sky * np.nan, np.ones_like(sky), 1)

    def test_synthetic_range_arc_is_not_an_echo(self) -> None:
        grid = np.ones((321, 321), bool)
        r, c = np.indices(grid.shape)
        d = np.hypot(r - 160, c - 160)
        rows, cols = np.where(d <= 135)
        radius = d[rows, cols]
        values = np.full((len(rows), 3), -32, np.float32)
        values[radius > 114, :2] = np.nan
        q = blend.trust(grid, rows, cols, values)
        self.assertGreater(q[radius < 20].min(), 0.99)
        self.assertTrue((q[radius > 132] == 0).all())
        self.assertTrue((q[radius > 114, :2] == 0).all())
        # Changing the places with clear readings into storms cannot
        # change the weights. An artificial echo only at the final gate
        # must not form a circle even in the first forecast.
        values[radius > 132, 2] = 38
        np.testing.assert_equal(blend.trust(grid, rows, cols, values), q)
        for h in (1, 4, 12):
            out = blend.combine(values, np.full_like(values, -32), q, h, np.ones(len(q), "f"))
            np.testing.assert_equal(out, -32)

    def test_forecast_can_keep_and_lose_cores_without_filling_the_gaps(self) -> None:
        sky = np.full((11, 3), -32, "f")
        radar = sky.copy()
        radar[[3, 7]] = [46, 40, 35]
        contrast = np.linspace(-1, 1, len(sky), dtype="f")
        q = np.ones_like(sky)
        for h in storm.STORM_LEADS:
            v = blend.combine(radar, sky, q, h, contrast)
            np.testing.assert_equal(np.flatnonzero(v[:, 0] >= 5), [3, 7])
            self.assertTrue((v[:, 1] <= v[:, 0]).all())
            if h >= 4:
                np.testing.assert_equal(v[[3, 7]], radar[[3, 7]])
        # The anchor is the tracked forecast for that hour. It must disappear
        # as soon as the predicted core itself decays.
        radar[7] = -32
        np.testing.assert_equal(blend.combine(radar, sky, q, 12, contrast)[7], -32)
        radar[3] = np.nan
        sky[3] = [40, 34, 25]
        np.testing.assert_equal(blend.combine(radar, sky, q, 12, contrast)[3], sky[3])
        np.testing.assert_equal(blend.combine(radar, sky, q * 0, 12, contrast), sky)

    def test_cloud_anomalies_modulate_weak_echoes_only_where_supported(self) -> None:
        sky = np.full((5, 3), -32, "f")
        radar = np.full_like(sky, 18)
        contrast = np.array([-0.9, 0, 0.9, 0, -0.9], "f")
        q = np.ones_like(sky)
        v = blend.combine(radar, sky, q, 12, contrast)
        self.assertTrue(5 <= v[1, 0] < v[2, 0])
        self.assertGreater(v[2, 0], 20)
        np.testing.assert_equal(v[[0, 4]], -32)
        np.testing.assert_equal(v[1], v[3])
        for bad in (contrast[:-1], contrast * 2, contrast * np.nan):
            with self.assertRaises(ValueError):
                blend.combine(radar, sky, q, 5, bad)

    def test_strong_echo_has_sharp_edges_and_no_added_neighbors(self) -> None:
        sky = np.full((21, 3), -32, "f")
        radar = sky.copy()
        radar[10] = [46, 40, 35]
        out = blend.mix(radar, sky, np.ones_like(sky), 1)
        self.assertTrue((out[10] > 30).all())
        np.testing.assert_equal(np.flatnonzero(out[:, 0] >= 5), [10])
        self.assertLessEqual(out[10, 0], radar[10, 0])
        np.testing.assert_equal(blend.mix(radar, sky, np.zeros_like(sky), 1), sky)
        np.testing.assert_equal(blend.mix(sky, radar, np.zeros_like(sky), 1), radar)

    def test_continental_prediction_without_radar_or_satellite(self) -> None:
        expected = np.array([[30, 25, 22], [-32, -32, -32]], "f")
        core = np.zeros((2, 5), "f")
        with (
            patch.object(blend, "OpenForecast") as factory,
            patch.object(blend, "atmosphere", return_value=core),
        ):
            factory.return_value.cells = 2
            factory.return_value.fields.return_value = expected
            predictor = blend.Continental(
                None, None, None, 0, np.zeros((2, 3)), np.arange(2), core, None
            )
            fields = predictor.fields(1, core, core)
        np.testing.assert_equal(np.column_stack(list(fields.values())), expected)
        for k in storm.ECHO_KEYS:
            self.assertEqual(
                predictor.extent["1"][k],
                {"cells": 2, "radar_context": 0, "outside_5": 1, "outside_20": 1},
            )
        self.assertEqual(predictor.stats["1"], {})

    def test_verification_excludes_missing_data_and_missing_boundaries(self) -> None:
        row, col = np.indices((32, 32)).reshape(2, -1)
        obs = np.full((len(row), 3), 22, "f")
        pred = obs.copy()
        obs[col < 4] = np.nan
        pred[col > 18] = np.nan
        result = echo_metrics.summarize(echo_metrics.counts(row, col, obs, pred))
        t = result["reflectivity"]["20"]
        self.assertEqual(t["pairs"], 32 * 15)
        self.assertEqual(t["observed_edges"], 0)
        self.assertEqual(t["forecast_edges"], 0)
        self.assertEqual(t["csi"], 1)
        self.assertAlmostEqual(t["fss_33km"], 1)
        pred[col == 10] = -32
        again = echo_metrics.summarize(echo_metrics.counts(row, col, obs, pred))
        self.assertGreater(again["reflectivity"]["20"]["forecast_edges"], 0)
