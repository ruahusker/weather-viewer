"""Checks for the observation-only lifecycle experiment and native integration."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains import pacific_confidence as features
from pipeline.plains import pacific_echo as echo
from pipeline.plains import pacific_regional as regional
from pipeline.plains import pacific_survival as survival
from scripts import check_fart_release as release
from scripts import r38_first_hour as first_hour
from scripts import r38_pressure_replay as pressure
from scripts import r38_replay_reference as display
from scripts import r38_scorecard, r38_seal, r38_weekly_audit
from scripts import r38_survival_check as check

POINT = (-1.25, 6, 0, 3)


class SurvivalTest(unittest.TestCase):
    def test_seven_day_blocks_are_paired_by_launch(self) -> None:
        dates = ["2026010100", "2026010700", "2026010800", "2026010900", "2026012900"]
        np.testing.assert_array_equal(
            r38_weekly_audit.blocked_days(dates), [0, 0, 1, 1, 4]
        )
        for wrong in ([], dates + dates[:1], dates + ["2027010100"]):
            with self.assertRaises(ValueError):
                r38_weekly_audit.blocked_days(wrong)
        values = np.tile([[0.3, 0.2, 0.6]], (9, 1))
        self.assertEqual(
            r38_weekly_audit.differences(values)["range95"], [[0.3, 0.3], [0.4, 0.4]]
        )

    def test_preliminary_scan_end_and_issue_guards(self) -> None:
        stamp = "2027010201"
        issue = check.issue_hour(stamp)
        valid = (issue + 1) * 3600
        a = SimpleNamespace(
            times=np.arange(10).reshape(2, 5), dbz=np.zeros((2, 5, 4, 4))
        )
        with (
            TemporaryDirectory() as d,
            patch.object(first_hour, "at_launch", return_value=a),
        ):
            p = Path(d)
            raw = p / "current" / stamp
            raw.mkdir(parents=True)
            np.savez(raw / "launch.npz", issue=issue, seconds=a.times, radar=a.dbz)
            archive = p / "ncr" / stamp
            archive.mkdir(parents=True)
            for station in first_hour.CENTERS:
                np.savez(
                    archive / (station + ".npz"),
                    starts=[0, 0, valid - 550],
                    ends=[0, 0, valid - 325],
                    keys=["", "", "sweep"],
                    leads=[-1, 0, 1],
                )
            self.assertTrue(first_hour.sources(p, stamp, valid - 320)["preliminary"])
            self.assertFalse(first_hour.sources(p, stamp, valid)["preliminary"])
            with self.assertRaises(ValueError):
                first_hour.sources(p, stamp, valid - 330)
            np.savez(raw / "launch.npz", issue=issue + 1, seconds=a.times, radar=a.dbz)
            with self.assertRaises(ValueError):
                first_hour.sources(p, stamp, valid)

    def test_low_marker_requires_closed_water_and_real_pressure_values(self) -> None:
        y, x = np.indices((161, 161))
        bowl = 997 + ((y - 80) ** 2 + (x - 80) ** 2) / 1600
        ocean = np.ones_like(x, bool)
        smooth = pressure.pressure_surface(bowl, ocean)
        self.assertEqual(pressure.closed_low(smooth)[:2], [80, 80])
        self.assertGreater(len(pressure.contours(smooth)["lines"]), 0)
        self.assertIsNone(pressure.closed_low(smooth[:98]))
        self.assertIsNone(pressure.closed_low(np.ones_like(bowl) * 1000))
        self.assertIsNone(pressure.closed_low(np.full_like(bowl, np.nan)))
        ocean[80:, 91:] = False
        self.assertIsNone(pressure.closed_low(pressure.pressure_surface(bowl, ocean)))
        with self.assertRaises(ValueError):
            pressure.pressure_surface(bowl * 100, ocean)
        with self.assertRaises(ValueError):
            pressure.pressure_surface(bowl, np.zeros_like(ocean))

    def test_case_annotation_has_identical_observed_cells(self) -> None:
        data = {
            "20": {"covered_measured": 3, "covered_forecast": [1, 2, 4]},
            "box": 200,
            "observed": 10,
        }
        stats = {
            "valid": [10] * 3,
            "events": [3] * 3,
            "hits": [1, 1, 2],
            "forecasts": [1, 2, 4],
        }
        point = r38_scorecard.case_frame(data, stats)
        self.assertEqual(point["valid"], 10)
        self.assertEqual(point["r38"], 4)
        self.assertEqual(point["observed"], 3)
        for key in ["forecasts", "events", "valid"]:
            with self.assertRaises(ValueError):
                r38_scorecard.case_frame(data, {**stats, key: [1, 2, 7]})

    def test_release_checker_requires_declared_pin_and_paired_weights(self) -> None:
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "plains/r38"
            folder.mkdir(parents=True)
            for name in (*regional.FILES, "lifetime.pt", "lifecycle.pt", "survival.pt"):
                (folder / name).write_bytes(b"example")
            (folder / "settings.json").write_text('{"lifetime": {}}')
            spec = {
                "version": regional.VERSION,
                "candidate": "sample",
                "files": {p.name: release.digest(p) for p in folder.iterdir()},
                "innovation": True,
                "lifecycle": "seedChange",
                "survival": {
                    "version": survival.VERSION,
                    "features": features.VERSION,
                    "freeze": r38_seal.FREEZE,
                    "point": POINT,
                },
            }
            manifest = folder / "release.json"

            def verify() -> None:
                manifest.write_text(json.dumps(spec))
                files = {p.relative_to(root) for p in folder.iterdir()}
                env = {
                    "WX_PLAINS_PACIFIC_R37": "1",
                    "WX_PLAINS_PACIFIC_R38": release.digest(manifest),
                }
                release.verify_pacific(root, files, env)

            verify()
            for point in ((-2, 6, 0), (-2, 10, 0, 3), (-2, 6, 0, float("nan"))):
                spec["survival"]["point"] = point
                with self.assertRaises(ValueError):
                    verify()
            spec["survival"]["point"] = POINT
            (folder / "survival.pt").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                verify()
            spec.pop("survival")
            with self.assertRaises(ValueError):
                verify()

    def test_clock_guard_includes_both_forecast_endpoints(self) -> None:
        used = r38_scorecard.clocks(["2026010100"])
        self.assertEqual(len(used), 20)
        self.assertTrue(used & r38_scorecard.clocks(["2026010119"]))
        self.assertFalse(used & r38_scorecard.clocks(["2026010200"]))

    def test_issued_changes_are_prefix_invariant_and_no_wraparound(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.integers(-127, 128, size=(18, 8, 86), dtype=np.int8)
        x[0, :, 2] = -127
        x[1, :, 2] = 127
        out = survival.predictors(x)
        self.assertFalse(out[0, :, 86:].any())
        self.assertTrue((out[1, :, 86] == 127).all())
        for h in [1, 3, 4, 12, 17]:
            np.testing.assert_array_equal(out[:h], survival.predictors(x[:h]))
        for a in (x[:0], x.astype("f"), x[..., :85], np.concatenate((x, x))):
            with self.assertRaises(ValueError):
                survival.predictors(a)

    def test_block_registration_and_coverage(self) -> None:
        a = np.zeros((8, 12), dtype="f")
        a[4:, :4] = 25
        a[4:6, 8:] = 20
        np.testing.assert_equal(features.pool(a), [[0, 0, 0], [25, 0, 10]])
        with self.assertRaises(ValueError):
            features.pool(a[:, 1:])
        field = features.columns(
            np.zeros((8, 8, 12), "i1"),
            np.zeros((56, 2, 3), "i1"),
            np.zeros((4, 8, 12), "f"),
            a,
            a,
            a,
        )
        self.assertEqual(field.shape[0], survival.N_INPUTS)
        # The nine-tile neighborhood extends the outermost column at the edge.
        edge = np.pad([[0, 0, 0], [1, 0, 0.5]], 4, mode="edge")
        window = np.lib.stride_tricks.sliding_window_view(edge, (9, 9))
        expected = np.rint(30 * window.mean((-1, -2)))
        np.testing.assert_array_equal(field[survival.COVERAGE], expected)

    def test_monotonic_intensities_and_protected_cores(self) -> None:
        z = np.r_[-32, np.arange(5, 65, 0.01)].astype("f")
        for shift in [-10, -5.5, 0, 3.0, 7.0]:
            adjusted = survival.correct(z, np.full_like(z, shift))
            self.assertTrue((np.diff(adjusted) >= 0).all())
            self.assertTrue((adjusted[z < 35] < 35).all())
            np.testing.assert_array_equal(adjusted[z >= 35], z[z >= 35])
            self.assertFalse((adjusted[z < 5] >= 5).any())
            self.assertAlmostEqual(
                float(adjusted[np.argmin(abs(z - (20 - shift)))]), 20, places=4
            )
        np.testing.assert_array_equal(survival.correct(z, np.zeros_like(z)), z)
        for invalid in [np.nan, 7.1, -10.1]:
            with self.assertRaises(ValueError):
                survival.correct(z, np.full_like(z, invalid))

    def test_coastal_interpolation_preserves_uniform_signal_and_locality(self) -> None:
        r, c = np.indices((18, 22))
        cells = np.stack([r.ravel(), c.ravel()])
        x = np.full((3, r.size, 3), 7, dtype="f")
        y = np.arange(40, 48)
        w = np.ones(len(y), "f")
        w[-1] = 0
        offset = survival.reconstruct(cells, x, y, y, w)
        np.testing.assert_allclose(offset[:, :-1], 7, atol=1e-5)
        self.assertFalse(offset[:, -1].any())
        x = np.random.default_rng(6).random(x.shape, dtype="f")
        keep = ((cells >= 7) & (cells < 15)).all(0)
        full = survival.reconstruct(cells, x, y, y, w)
        crop = survival.reconstruct(cells[:, keep], x[:, keep], y, y, w)
        np.testing.assert_allclose(full, crop, atol=1e-6)
        with self.assertRaises(ValueError):
            survival.reconstruct(cells[:, :5], x[:, :5], y, y, w)

    def test_transition_and_return_to_background(self) -> None:
        w = np.array([0, 0.5, 1], "f")
        weight = np.stack([survival.taper(h, w) for h in range(1, 19)])
        self.assertFalse(weight[0].any())
        self.assertFalse(weight[:, 0].any())
        np.testing.assert_allclose(
            weight[[1, 2, 3, 15, 16, 17], 2], [1 / 3, 2 / 3, 1, 1, 2 / 3, 1 / 3]
        )
        x = np.zeros((18, 3, 3), "f")
        supported = survival.shift(x, weight, *POINT)
        x[..., 2] = 1
        departing = survival.shift(x, weight, *POINT)
        np.testing.assert_allclose(supported, 7 * weight)
        np.testing.assert_allclose(departing, -10 * weight)
        for h in (0, 19):
            with self.assertRaises(ValueError):
                survival.taper(h, w)

    def test_native_calculation_matches_unmodified_predecessor(self) -> None:
        cfg = echo.Settings(
            (1,), ((0.6, 0.4, 0.3, 0.1),), response="distribution", handover=True
        )
        water = np.ones((8, 12), "f")
        water[:, :2] = 0
        iy, ix = np.nonzero(water)
        image = np.linspace(5, 46, water.size).reshape(water.shape).astype("f")
        model = SimpleNamespace(
            scene=SimpleNamespace(scene=SimpleNamespace(issue=56)),
            region=np.s_[:, :],
            water=water,
            settings=cfg,
            intensity=lambda h: image,
        )
        base = regional.Series.compute(56, model, iy, ix)
        net = survival.Survival().eval()
        with patch.object(
            features, "evaluate", return_value=(image, np.zeros((86, 2, 3), "i1"))
        ):
            trial = regional.Series.compute(56, model, iy, ix, net, POINT)
        np.testing.assert_array_equal(trial.values, base.values)
        self.assertFalse(trial.offsets[0].any())
        native = np.full(water.size, 20, dtype="f")
        idx = np.ravel_multi_index((iy, ix), water.shape)
        outside = np.flatnonzero(water.ravel() == 0)
        for h in [0, 1, 3, 6, 16, 18, 19, 84]:
            old = base.merge(56, h, native.copy(), idx, water[iy, ix])
            new = trial.merge(56, h, native.copy(), idx, water[iy, ix])
            np.testing.assert_array_equal(new[old >= 35], old[old >= 35])
            np.testing.assert_array_equal(new[outside], native[outside])
            if h in (0, 1, 19, 84):
                np.testing.assert_array_equal(new, old)
            else:
                expected = survival.correct(old[idx], trial.offsets[h - 1])
                np.testing.assert_array_equal(new[idx], np.round(expected, 2))

    def test_checkpoint_boundary(self) -> None:
        with TemporaryDirectory() as d:
            p = Path(d) / "test.pt"
            values = {
                "version": survival.VERSION,
                "years": [2021, 2022, 2023],
                "model": survival.Survival().state_dict(),
            }
            torch.save(values, p)
            self.assertFalse(survival.load(p).training)
            values["years"].append(2026)
            torch.save(values, p)
            with self.assertRaises(ValueError):
                survival.load(p)

    def test_missing_launch_returns_exact_public_baseline(self) -> None:
        stamp = "2026051900"
        t = check.issue_hour(stamp)
        radar = SimpleNamespace(seconds=np.arange(10).reshape(2, 5))
        obs = np.arange(18 * 2 * 5).reshape(18, 2, 5)
        with (
            TemporaryDirectory() as d,
            patch.object(check, "initial", return_value=radar),
        ):
            path = Path(d)
            src, dst = path / f"{stamp}.npz", path / "pred.npz"
            np.savez(src, issue=t, t0=radar.seconds[1], dbz=obs, arms=["r36c", "r37"])
            with self.assertLogs(check.LOG, "WARNING"):
                self.assertTrue(check.fallback(path, stamp, src, dst))
            with np.load(dst) as f:
                np.testing.assert_array_equal(f["dbz"], obs[:, 1])
            np.savez(
                src, issue=t + 1, t0=radar.seconds[1], dbz=obs, arms=["r36c", "r37"]
            )
            with self.assertRaises(ValueError):
                check.fallback(path, stamp, src, dst)

    def test_only_the_display_module_matches_earlier_visual_references(self) -> None:
        start = datetime(2027, 1, 2, 1, tzinfo=UTC)
        for name, offset in (("hrrr", 1), ("rrfs", 7)):
            for h in range(19):
                run, lead, _ = display.reference(name, start, h, previous=True)
                self.assertEqual(lead, h + offset)
                self.assertEqual(
                    run + timedelta(hours=lead), start + timedelta(hours=h)
                )


if __name__ == "__main__":
    unittest.main()
