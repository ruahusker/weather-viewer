"""Tests for the native radar signal, its missing values and extra site sampling."""

from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.plains import (
    companions,
    expanded_scores,
    radar_history,
    storm_detail,
    storm_spatial,
    storm_track,
    track_scores,
    train_storm_growth,
)
from pipeline.plains.storm_detail import Recipe, combine, transport
from pipeline.plains.storm_features import STEPS

TRIAL = Recipe((0.4,) * 12, (1.0,) * 12, 3, 18)
TRACK = storm_track.Tracked((0.6,) * 12, (0.9,) * 12, 1.0)


class DetailTests(unittest.TestCase):
    def test_wider_fit_requires_new_validation_and_stable_short_leads(self) -> None:
        self.assertEqual(expanded_scores.TEST, (2,))
        self.assertTrue(set(expanded_scores.TEST).isdisjoint(track_scores.TEST))
        previous = {
            "1-3": {
                layer: {
                    "spatial": {"contrast": 3.9, "observed": 4, "mae": 2.2},
                    "20": {"growth": {"fss_33km": 0.65}},
                    "35": {"growth": {"fss_33km": 0.42}},
                }
                for layer in expanded_scores.ECHO_KEYS
            },
            "7-12": {
                "reflectivity": {"20": {"growth": {"csi": 0.05, "fss_33km": 0.19}}}
            },
        }
        candidate = deepcopy(previous)
        with patch.object(
            track_scores, "quality", side_effect=lambda r: 1 if r is candidate else 0
        ):
            self.assertFalse(expanded_scores.better(candidate, previous))
            candidate["7-12"]["reflectivity"]["20"]["growth"]["csi"] = 0.07
            self.assertTrue(expanded_scores.better(candidate, previous))
            with patch.dict(
                candidate["7-12"]["reflectivity"]["20"]["growth"], {"fss_33km": 0.13}
            ):
                self.assertFalse(expanded_scores.better(candidate, previous))
            for field in candidate["1-3"].values():
                for bad in ({"contrast": 1.8}, {"mae": 2.4}):
                    with patch.dict(field["spatial"], bad):
                        self.assertFalse(expanded_scores.better(candidate, previous))
                with patch.dict(field["35"]["growth"], {"fss_33km": 0.39}):
                    self.assertFalse(expanded_scores.better(candidate, previous))

    def test_tracking_keeps_gaps_limited_peaks_and_evolution(self) -> None:
        # New echoes, a steady core, a weakening band, measured gaps, and missing
        # observations share one set of tracked fields.
        launch = np.repeat(
            np.array([0, 48, 27, 0, np.nan, 19], "f")[:, None], 3, axis=1
        )
        mean = np.repeat(np.array([0, 25, 27, 25, np.nan, 19], "f")[:, None], 3, axis=1)
        prediction = np.repeat(
            np.array([35, 33, -32, 24, 7, np.nan], "f")[:, None], 3, axis=1
        )
        source = prediction.copy()
        prediction[1, 1] = 54
        out = TRACK.blend(prediction, launch, mean, 1)
        self.assertEqual(out[0, 0], 35)
        self.assertGreater(out[1, 0], 33)
        self.assertLessEqual(out[1, 0], 48)
        self.assertLessEqual(out[1, 1], out[1, 0])
        self.assertLess(out[2, 0], 20)
        self.assertLess(out[3, 0], 5)
        self.assertEqual(out[4, 0], 7)
        self.assertTrue(np.isnan(out[5]).all())
        np.testing.assert_array_equal(prediction[:, 0], source[:, 0])
        with self.assertRaises(ValueError):
            TRACK.blend(prediction, launch, mean, 0)

    def test_every_tracking_curve_is_pinned_and_uses_different_test_sites(self) -> None:
        self.assertFalse(set(track_scores.TEST) & {0, 1, 2})
        old = storm_track.restore(json.loads(json.dumps(TRIAL.record())))
        self.assertEqual(old, TRIAL)
        trials = track_scores.settings(np.full((12, 3, 8), 0.4, dtype="f"))
        self.assertGreater(len(trials), 1)
        for name, (recipe, cuts) in trials.items():
            self.assertTrue(((cuts > 0) & (cuts < 1)).all())
            if name == "original":
                self.assertIsNone(recipe)
                continue
            self.assertEqual(
                storm_track.restore(json.loads(json.dumps(recipe.record()))), recipe
            )
            self.assertGreater(recipe.mean[0], recipe.mean[-1])
        for change in [
            {"fine": [0.3] * 12},
            {"growth": float("nan")},
            {"mean": [0.6] * 11 + [0.7]},
            {"window": 3.0},
            {"unverified": True},
        ]:
            with self.assertRaises(ValueError):
                storm_track.restore({**TRACK.record(), **change})

    def test_expansion_only_reads_the_two_additional_training_sites(self) -> None:
        sample = train_storm_growth
        for development, rank in [(False, 2), (True, 0), (True, 1), (False, -1)]:
            with self.assertRaises(ValueError):
                sample.read_cases(development, True, rank=rank)
        parts = [
            (
                np.full((2, 4), n),
                np.full((2, 3), n),
                {
                    "context": "fixed",
                    "dates": 2,
                    "hash": str(n),
                    "rows": 2,
                    "leads": [1, 1],
                },
            )
            for n in range(3)
        ]
        with patch.object(sample, "read_cases", side_effect=parts) as read:
            x, y, record = sample.expanded_training(True)
            self.assertTrue(all(not c.args[0] for c in read.call_args_list))
            self.assertEqual(
                [c.kwargs["rank"] for c in read.call_args_list], [None, 0, 1]
            )
            self.assertEqual(record["cases"], 6)
            self.assertNotIn("dates", record)
            self.assertEqual(record["leads"], [3, 3])
            np.testing.assert_array_equal(x[:, 0], y[:, 0])
        with (
            patch.object(sample, "read_cases", side_effect=[parts[1]] * 3),
            self.assertRaises(ValueError),
        ):
            sample.expanded_training(True)
        with self.assertRaises(ValueError):
            sample.destination(False, True, True)
        self.assertNotEqual(
            sample.destination(False, False), sample.destination(False, False, True)
        )

    def test_only_the_verified_radar_recipe_can_ship(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            parent = Path(work)
            (parent / "manifest.json").write_text("{}")
            parent_digest = companions.digest(parent / "manifest.json")
            model = parent / "fart-trial"
            model.mkdir()
            files = {}
            for name in companions.EXTRA_FILES["storm"]:
                (model / name).write_text(name)
                files[name] = companions.digest(model / name)
            report = {
                "approved": True,
                "leads": list(range(1, 13)),
                "files": files,
                "parent": parent_digest,
                "last_valid": 23,
                "first_issue": 10,
                "cases": 360,
                "dates_by_lead": [30] * 12,
                "detail": TRIAL.record(),
                "selection": {
                    "files": files,
                    "parent": parent_digest,
                    "last_valid": 9,
                    "detail": TRIAL.record(),
                    "method": companions.digest(Path(storm_detail.__file__)),
                },
            }

            def validate() -> None:
                verification = model / "verification.json"
                verification.write_text(json.dumps(report))
                manifest = model / "manifest.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "parent": parent_digest,
                            "version": model.name,
                            "kind": "storm",
                            "files": {
                                **files,
                                verification.name: companions.digest(verification),
                            },
                        }
                    )
                )
                companions.check(
                    model, "storm", parent, companions.digest(manifest), 24
                )

            validate()
            for change in [
                {"method": "old implementation"},
                {"detail": {**TRIAL.record(), "window": 5}},
                {"last_valid": report["first_issue"]},
            ]:
                with (
                    patch.dict(report["selection"], change),
                    self.assertRaises(ValueError),
                ):
                    validate()
            report["selection"]["detail"] = TRACK.record()
            report["detail"] = TRACK.record()
            with self.assertRaises(ValueError):
                validate()
            report["selection"]["tracking"] = companions.digest(
                Path(storm_track.__file__)
            )
            with self.assertRaises(ValueError):
                validate()
            dependencies = {
                name: companions.digest(Path(storm_track.__file__).with_name(name))
                for name in ("storm_model.py", "storm_features.py")
            }
            report["selection"]["dependencies"] = dependencies
            validate()
            for name in dependencies:
                with patch.dict(dependencies, {name: "different code"}), self.assertRaises(ValueError):
                    validate()
            del report["detail"]
            with self.assertRaises(ValueError):
                validate()
            del report["selection"]
            validate()  # Earlier releases have no reconstruction stage.

    def test_unambiguous_calibration(self) -> None:
        saved = json.loads(json.dumps(TRIAL.record()))
        self.assertEqual(Recipe.load(saved), TRIAL)
        for invalid in (
            {"window": 2},
            {"mean": [0.1]},
            {"mean": [1.2] * 12},
            {"fine": [-1] * 12},
            {"method": "unknown"},
            {"divergence": float("nan")},
        ):
            with self.assertRaises(ValueError):
                Recipe.load({**saved, **invalid})

    def test_native_structure_translates_once(self) -> None:
        # One grid cell eastward per 20 minutes. Backward displacements give
        # the source of the narrow strong band, including the original peak.
        y, x = np.indices((9, 20)).reshape(2, -1)
        field = np.full((len(x), 3), 20, "f")
        field[x == 8] = 40
        field[y == 2, 1] = np.nan
        v = np.column_stack((-np.ones(len(y)), np.zeros(len(y))))
        before = field.copy()
        for h in (1, 2, 3):
            native, mean = transport(y, x, v, h, field, field, 3)
            np.testing.assert_array_equal(
                np.where(native[:, 0] == 40)[0], np.where(x == 8 + h * STEPS)[0]
            )
            self.assertTrue(np.isnan(native[x < h * STEPS]).all())
            self.assertTrue(np.isnan(native[y == 2, 1]).all())
            np.testing.assert_allclose(
                mean[(y == 5) & (x == 8 + h * STEPS)], 80 / 3, rtol=1e-5
            )
            target = np.full_like(field, 27)
            target[y == 2, 1] = np.nan
            adjusted = TRIAL.apply(y, x, v, h, field, field, target)
            self.assertTrue(np.all(adjusted[x == 8 + h * STEPS, 0] > 37))
            np.testing.assert_array_equal(
                adjusted[x < h * STEPS], target[x < h * STEPS]
            )
            np.testing.assert_array_equal(np.isnan(adjusted), np.isnan(target))
        np.testing.assert_equal(field, before)

    def test_native_detail_never_adds_noise_or_fills_holes(self) -> None:
        y, x = np.indices((8, 8)).reshape(2, -1)
        include = x != 4
        y, x = y[include], x[include]
        initial = np.full((len(x), 3), -32, "f")
        delta = np.full((len(x), 2), 0, "f")
        delta[:, 0] = -1 / STEPS
        new = initial.copy()
        new[(x == 2) & (y == 4)] = 34.5
        initial[0] = np.nan
        new[0] = np.nan
        adv, avg = transport(y, x, delta, 1, initial, initial, 3)
        self.assertTrue(np.isnan(adv[x == 5]).all())
        self.assertTrue(np.isnan(avg[x == 5]).all())
        np.testing.assert_equal(combine(new, adv, avg, 1, TRIAL), new)
        # A coherent band forecast to disappear can dissipate completely.
        intense = np.full_like(initial, 42)
        gone = np.full_like(initial, -32)
        np.testing.assert_equal(
            TRIAL.apply(y, x, delta, 1, intense, intense, gone), gone
        )

    def test_spatial_recipe_does_not_change_coverage_or_exceed_peaks(self) -> None:
        rng = np.random.default_rng(8124)
        y, x = np.indices((45, 21)).reshape(2, -1)
        delta = rng.normal(0, 0.3, size=(len(x), 2)).astype("f")
        initial, target = rng.uniform(5, 60, (2, len(y), 3)).astype("f")
        target[:, 1] = np.minimum(target[:, 0], target[:, 1])
        target[::5, 1] = np.nan
        orig = target.copy()
        for h in (1, 7, 12):
            obs, _ = transport(y, x, delta, h, initial, initial, 3)
            actual = TRIAL.apply(y, x, delta, h, initial, initial, target)
            self.assertTrue(np.array_equal(np.isfinite(actual), np.isfinite(target)))
            self.assertFalse(np.any(actual[:, 1] > actual[:, 0]))
            self.assertFalse(np.any(actual > np.fmax(target, obs) + 0.006))
            self.assertTrue(np.all((actual == -32) | (actual >= 5) | np.isnan(actual)))
            np.testing.assert_array_equal(
                actual,
                TRIAL.apply(
                    y + 219, x + 102, delta.astype("f2"), h, initial, initial, target
                ),
            )
        np.testing.assert_array_equal(target, orig)
        for h in (0, 13):
            with self.assertRaises(ValueError):
                TRIAL.apply(y, x, delta, h, initial, initial, target)


class SpatialTests(unittest.TestCase):
    def test_alternate_sites_and_original_footprint_are_disjoint(self) -> None:
        for i in range(0, 2200, 23):
            day = date(2020, 4, 4) + timedelta(days=i)
            selected = storm_spatial.sites(day)
            self.assertEqual(len(selected), storm_spatial.MEMBERS)
            for first, second in combinations(
                [*selected, radar_history.chosen_site(day)], 2
            ):
                self.assertGreaterEqual(
                    storm_spatial.separation(first, second), storm_spatial.SEPARATION
                )
            self.assertEqual(selected, storm_spatial.sites(day))

    def test_missing_or_future_low_scan_never_becomes_clear_air(self) -> None:
        day = datetime(2025, 6, 6, 4, tzinfo=UTC)
        listing = (
            b"<ListBucketResult><Contents><Key>OAX_N0B_2025_06_06_03_35_00</Key></Contents>"
            b"<Contents><Key>OAX_N0B_2025_06_06_03_57_00</Key></Contents></ListBucketResult>"
        )
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(radar_history, "fetch", return_value=listing),
            patch.object(radar_history, "decode") as decode,
        ):
            dest = Path(name) / "test.npz"
            decode.return_value = (
                np.zeros((1, 1)),
                storm_spatial.ANTENNAS["OAX"],
                0,
                1,
            )
            with self.assertRaises(ValueError):
                storm_spatial.base_observations(None, "OAX", day, 2, dest)
            self.assertFalse(dest.exists())
            decode.return_value = (
                np.zeros((1, 1)),
                storm_spatial.ANTENNAS["OAX"],
                int(day.timestamp()) - 1250,
                int(day.timestamp()) + 5,
            )
            with self.assertRaises(ValueError):
                storm_spatial.base_observations(None, "OAX", day, 2, dest)
            self.assertFalse(dest.exists())

    def test_arrival_time_checks_and_target_do_not_mix(self) -> None:
        issue = datetime(2025, 6, 6, 4, tzinfo=UTC)
        expected = [issue - timedelta(minutes=20), issue, issue + timedelta(hours=2)]
        listing = (
            b"<ListBucketResult>"
            + b"".join(
                b"<Contents><Key>"
                + (t - timedelta(minutes=3))
                .strftime("OAX_N0B_%Y_%m_%d_%H_%M_%S")
                .encode()
                + b"</Key></Contents>"
                for t in expected
            )
            + b"</ListBucketResult>"
        )
        readings = [
            (
                np.array([[j]]),
                storm_spatial.ANTENNAS["OAX"],
                int(t.timestamp()) - 180,
                int(t.timestamp()) - 100,
            )
            for j, t in enumerate(expected)
        ]
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(radar_history, "fetch", return_value=listing),
            patch.object(radar_history, "decode", side_effect=readings),
        ):
            dest = Path(name) / "test.npz"
            self.assertTrue(
                storm_spatial.base_observations(None, "OAX", issue, 2, dest)
            )
            with np.load(dest) as observed:
                self.assertEqual(observed["dbz"][:, 0, 0].tolist(), [0, 1, 2])
                self.assertTrue(np.all(observed["times"][:2, 2] <= issue.timestamp()))
                self.assertGreater(observed["times"][2, 1], issue.timestamp())
