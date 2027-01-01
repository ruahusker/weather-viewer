"""Private Pacific r38. Unit checks are offline, deterministic and independent of the active release."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_balance as balance
from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_clearing as clearing
from pipeline.plains import pacific_column as column
from pipeline.plains import pacific_decoder as decoder
from pipeline.plains import pacific_doppler as doppler
from pipeline.plains import pacific_echo as echo
from pipeline.plains import pacific_front as fronts
from pipeline.plains import pacific_gradient as gradient
from pipeline.plains import pacific_hydro as hydro
from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_lift as lift
from pipeline.plains import pacific_liquid as liquid
from pipeline.plains import pacific_moisture as moisture
from pipeline.plains import pacific_outflow as outflow
from pipeline.plains import pacific_pv as pv
from pipeline.plains import pacific_rain_motion as rain_motion
from pipeline.plains import pacific_rainflow as rain
from pipeline.plains import pacific_reservoir as reservoir
from pipeline.plains import pacific_spin as spin
from pipeline.plains import pacific_steering as steering
from pipeline.plains import pacific_structure as structure
from pipeline.plains import pacific_transport as motion
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from scripts import r38_build as build
from scripts import r38_calibrate as calibrate
from scripts import r38_distribution as distribution
from scripts import r38_examples as examples
from scripts import r38_front_train as front_train
from scripts import r38_radar_archive as archive
from scripts import r38_rain_train as rain_train
from scripts import r38_steering_train as steering_train
from scripts import r38_train as train
from scripts import r38_transfer as transfer
from scripts import r38_verify as verify
from scripts import r38_windows as windows


def setUpModule() -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


class Clocks(unittest.TestCase):
    def test_visible_scan_must_have_finished_processing(self) -> None:
        now = datetime(2024, 1, 5, 12, tzinfo=UTC)

        def key(end: int, receipt: int) -> str:
            a = now + timedelta(seconds=end)
            b = now + timedelta(seconds=receipt)
            return f"ABI-L2-CMIPC/a_C13_G18_e{a:%Y%j%H%M%S}1_c{b:%Y%j%H%M%S}1.nc"

        timely = key(-275, -222)
        files = [key(-200, 1), key(-12, -110), key(-12, 0), timely, key(-300, -210)]
        self.assertEqual(geo.causal_key(files, now, 13, 0), timely)
        with self.assertRaises(ValueError):
            geo.causal_key([key(-901, -1), key(10, 30)], now, 13, 0)
        with self.assertRaises(ValueError):
            geo.causal_key(files, now, 10, 0)
        with self.assertRaises(ValueError):
            geo.causal_key(files, now, 13, 30)

    def test_radar_cannot_use_later_outcome_or_late_product(self) -> None:
        stamp = "2023050612"
        issue = windows.issue_hour(stamp)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "ncr" / stamp
            folder.mkdir(parents=True)
            n = len(archive.LEADS)
            t = (issue + np.array(archive.LEADS)) * 3600 - 500
            arr = np.full((n, 128, 128), -32, np.int8)
            arr[1, 50:70] = 25
            file = folder / "VBX.npz"

            def write() -> None:
                np.savez(
                    file,
                    issue=issue,
                    leads=archive.LEADS,
                    dbz=arr,
                    coords=(-120.397, 34.839),
                    starts=t,
                    ends=t + 120,
                    ceiling=np.full(n, 75),
                    last=18,
                )

            write()
            before = windows.at_launch(root, stamp)
            self.assertTrue((before.dbz[1] == 25).any())
            self.assertTrue((before.dbz[:, 0] == -128).all())
            arr[2:] = 70
            t[2:] += 2700
            write()
            after = windows.at_launch(root, stamp)
            np.testing.assert_array_equal(before.dbz, after.dbz)
            with self.assertRaises(ValueError):
                windows.labels(root, stamp)
            t[1] += 450
            write()
            with self.assertRaises(ValueError):
                windows.at_launch(root, stamp)

    def test_extension_of_replay_does_not_rewrite_the_launch(self) -> None:
        stamp = "2024020112"
        issue = windows.issue_hour(stamp)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / stamp
            path.mkdir()
            n = len(archive.LEADS)
            t = np.zeros(n, dtype=int)
            t[:2] = (issue + np.array([-1, 0])) * 3600 - 500
            pixels = np.full((n, 128, 128), -128, np.int8)
            pixels[:2] = 12
            file = path / "LGX.npz"
            np.savez(
                file,
                issue=issue,
                leads=archive.LEADS,
                dbz=pixels,
                coords=(-124.1, 47.1),
                starts=t,
                ends=np.where(t > 0, t + 120, 0),
                keys=np.full(n, ""),
                ceiling=np.full(n, 75),
                last=0,
            )
            with patch.object(archive, "listing", return_value=[]):
                self.assertEqual(archive.collect(Path(name), "LGX", stamp, 1), 2)
                self.assertEqual(archive.collect(Path(name), "LGX", stamp, 0), 2)
            with np.load(file) as data:
                self.assertEqual(int(data["last"]), 1)
                np.testing.assert_array_equal(data["dbz"], pixels)
                np.testing.assert_array_equal(data["starts"], t)

    def test_year_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with self.assertRaises(ValueError):
                train.Examples(root, (2024, 2026))
            with self.assertRaises(ValueError):
                train.Examples(root, (2025,), storms=True)
            with self.assertRaises(ValueError):
                calibrate.histograms(root, "absent", 0.0, year=2026)
            with self.assertRaises(ValueError):
                calibrate.fit(
                    np.zeros((3, 3, 50)), np.ones((3, 3)), [], (0.0, 1.0, 1.0), 0.5
                )


class Kinematics(unittest.TestCase):
    def test_velocity_folds_and_motion_innovations(self) -> None:
        v = np.array([8.0, -11.0, -13.0, 2.0])
        background = np.array([5.0, 10.0, 11.0, -2.0])
        np.testing.assert_array_equal(
            doppler.residual(v, background, np.full(4, 12)), [3.0, 3.0, 0.0, 4.0]
        )
        with self.assertRaises(ValueError):
            doppler.residual(v, background, np.array([12, 6, 15, 20]))
        delta = np.ones((2, 3, 3), "f")
        t = np.zeros((3, 3), "f")
        np.testing.assert_array_equal(doppler.untracked(delta, t, t), delta)
        t[1] = 1
        z = doppler.untracked(delta, t, t)
        self.assertTrue((z[:, 1] > 0).all())
        self.assertLess(float(z[:, 1].max()), 0.02)
        t[0] = -1
        with self.assertRaises(ValueError):
            doppler.untracked(delta, t, t)

    def test_radial_no_data_means_no_forecast_change(self) -> None:
        delta, conf = doppler.analyze([], np.zeros((27, 128, 144), "f"))
        self.assertFalse(conf.any())
        rng = np.random.default_rng(3801)
        v = rng.normal(size=(4, *delta.shape)).astype("f")
        np.testing.assert_array_equal(doppler.corrected(v, delta), v)

    def test_signed_area_distinguishes_turning_from_folds(self) -> None:
        y, x = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
        turn = torch.stack([-y - x, x - y])[None]
        fold = torch.stack([-2 * x, y * 0])[None]
        self.assertTrue(torch.all(front_train.jacobian(turn) == 1))
        self.assertTrue(torch.all(front_train.jacobian(fold) == -1))

    def test_displacement_matches_known_translation(self) -> None:
        col, row = motion.grid()[:2]
        strut = np.stack([np.full_like(col, 4.25), np.full_like(row, -3.0)])
        result = motion.trace(np.zeros_like(strut), strut)
        np.testing.assert_allclose(result, -strut, atol=0.0001)
        np.testing.assert_allclose(motion.trace(result, strut, -1.0), 0, atol=0.0001)
        guide = -np.arange(6, dtype="f")[:, None, None, None] * strut
        actual = motion.coherent_paths(guide, np.broadcast_to(strut, guide.shape))
        np.testing.assert_allclose(actual, guide, atol=0.0001)
        sample = np.arange(36, dtype="f").reshape(6, 6)
        self.assertEqual(
            motion.sample(
                sample, np.full((1, 1), 7.0), np.full((1, 1), 3.0), edge=False
            ).item(),
            0.0,
        )

    def test_separate_now_and_previous_radar_directions(self) -> None:
        old = np.full((128, 128), -32.0, dtype="f")
        old[49:66, 26:44] = 35
        new = np.roll(old, (3, 8), (0, 1))
        u, v, w = motion.radar_motion(old, new, 1)
        self.assertAlmostEqual(u, 8)
        self.assertAlmostEqual(v, 3)
        self.assertGreater(w, 0.6)
        self.assertEqual(motion.radar_motion(old, new, 2), (0, 0, 0))
        times = np.array([[9 * 3600 - 120], [10 * 3600 - 120]])
        r = motion.LaunchRadar(
            np.stack([old, new])[:, None], times, np.array([[60, 88]])
        )
        r.validate(10)
        times[0, 0] += 300
        with self.assertRaises(ValueError):
            r.validate(10)

    def test_unobserved_and_clear_are_distinct(self) -> None:
        obs = np.full((2, 1, 16, 16), -32, np.int8)
        obs[:, :, 4:8, 4:8] = -128
        coords = np.array([[geo.NORTH + 40, geo.WEST + 40]])
        r = motion.LaunchRadar(obs, np.array([[3500], [7100]]), coords)
        r.validate(2)
        values, _, reliability = r.mosaic()
        self.assertEqual(values[1, 41, 41], 1)
        self.assertEqual(values[1, 45, 45], 0)
        self.assertTrue((values[0] == 0).all())
        self.assertTrue((reliability == 0).all())

    def test_regularization_reduces_artificial_fold(self) -> None:
        col, row = motion.grid()[:2]
        shear = np.stack([8 * np.sin(col), np.zeros_like(row)])
        guides = np.stack([0 * shear, shear, shear * 2])
        self.assertLess((1 + np.gradient(shear[0] / 4, axis=1)).min(), 0)
        paths = motion.coherent_paths(guides, np.zeros_like(guides))
        self.assertGreater((1 + np.gradient(paths[-1, 0] / 4, axis=1)).min(), 0)

    def test_incident_column_tapers_and_does_not_accumulate_increments(self) -> None:
        class Model:
            grid = NeuralAtmosV2Grid(nx=20, ny=18)

            @staticmethod
            def step(z, ctx, clock, h, dt_hours):
                a = z.clone()
                a[:, 1] += z[:, 3] * 0.1
                return a, z[:, :1], z[:, :2]

        shape = (1, 19, 27, 18, 20)
        first = torch.zeros(shape)
        update = first.clone()
        update[:, :, 3, 4:13, 4:13] = 5
        w = np.zeros(shape[-2:], np.float32)
        w[4:13, 4:13] = 1
        result = column.integrate(
            Model(), first, update, torch.zeros(1), torch.tensor([0]), w
        )
        self.assertEqual(tuple(result.state.shape), shape)
        torch.testing.assert_close(first, torch.zeros_like(first))
        torch.testing.assert_close(result.state[:, :, 3], update[:, :, 3])
        self.assertTrue(torch.all(result.state[:, :, :, 0] == 0))
        self.assertGreater(float(result.state[0, -1, 1, 8, 8]), 1)
        self.assertLessEqual(float(result.state[:, :, 19].abs().max()), 9)
        self.assertEqual(float(result.state[:, :, 22].abs().max()), 0)

    def test_front_mixture_and_bounds(self) -> None:
        z = torch.zeros((2, 9, 12, 12))
        p = torch.zeros((2, 5, 2, 24, 24))
        p[:, 2] = 5
        a, g, w, _ = fronts.mix(z, torch.tensor([3, 18]), p)
        torch.testing.assert_close(a, torch.ones_like(a))
        torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))
        torch.testing.assert_close(g, torch.zeros_like(g))


class Moisture(unittest.TestCase):
    def test_column_closure_convergence_and_pressure_tendency(self) -> None:
        p = np.array([1000, 925, 850, 700, 500, 250], "f")[:, None]
        d = np.zeros_like(p)
        tendency = np.zeros_like(p[0])
        np.testing.assert_array_equal(lift.omega(p, tendency, d), 0)
        d[:3] = -0.05
        omega = lift.omega(p, tendency, d)
        self.assertLess(float(omega[1, 0]), -5)
        self.assertEqual(float(omega[-1, 0]), 0)
        np.testing.assert_allclose(lift.omega(p, tendency, -d), -omega)
        result = lift.omega(p, tendency - 3, d * 0)
        self.assertGreater(float(result[1, 0]), -3)
        self.assertLess(float(result[1, 0]), -2)
        with self.assertRaises(ValueError):
            lift.omega(p[::-1], tendency, d)

    def test_lift_wet_dry_and_descent(self) -> None:
        t = np.full(3, 282.0, "f")
        p = np.full_like(t, 850)
        w = np.array([-22, -22, 22], "f")
        td = t - [0, 25, 0]
        cond, deficit, capacity = lift.reservoir(t, td, p, w)
        self.assertGreater(cond[0], 0)
        np.testing.assert_array_equal(cond[1:], 0)
        self.assertLess(deficit[0], 0)
        self.assertGreater(deficit[1], 0)
        self.assertGreater(capacity[1], capacity[0])
        self.assertGreater(deficit[2], 0)

    def test_parcels_have_no_wet_channel_or_future_dependency(self) -> None:
        a = np.zeros((19, 27, 128, 144), "f")
        x, y = motion.grid()[:2]
        first = lift.sample(a, 1, x, y)
        a[:, 5] = 10
        a[2:] += 30
        np.testing.assert_array_equal(first, lift.sample(a, 1, x, y))
        np.testing.assert_allclose(first[:3], 0, atol=1.0e-4)
        self.assertFalse(first[5].any())
        self.assertTrue((first[6] > 0).all())

    def test_late_satellite_data_is_rejected(self) -> None:
        history = {"issue": 20, "lags": [3, 6]}
        goes = {"hours": 20, "clocks": np.full((6, 2), 20 * 3600 + 1)}
        with self.assertRaisesRegex(ValueError, "Unissued"):
            clearing.tendencies(20, goes, history)


class Decoder(unittest.TestCase):
    def test_direct_wet_ablation_and_parcel_features(self) -> None:
        model = decoder.BandNet(
            4, omit_wet=True, parcels=True, distribution=True
        ).eval()
        f = torch.randn((1, bands.FINE, 32, 32))
        z = torch.randn((1, bands.COARSE + lift.CHANNELS, 8, 8), requires_grad=True)
        q = model.forecast(f, z)
        q.sum().backward()
        self.assertFalse(z.grad[:, 14].any())
        self.assertTrue(z.grad[:, 38:45].any())
        self.assertTrue(z.grad[:, bands.COARSE :].any())
        with self.assertRaises(ValueError):
            model.forecast(f, z[:, : bands.COARSE])

    def test_local_rank_does_not_impose_a_pattern_or_reverse_thresholds(self) -> None:
        p = np.broadcast_to(
            np.array([0.8, 0.4, 0.2, 0.01], "f")[None, :, None, None], (2, 4, 64, 64)
        ).copy()
        obs = np.zeros((2, 64, 64), "int8")
        uniform = structure.localize(p, obs, 1.0, distribution=True, rank=True)
        np.testing.assert_allclose(uniform, p, atol=1e-6)
        obs[0, :, 34:36] = 75
        r = structure.localize(p, obs, 1.0, distribution=True, rank=True)
        self.assertLessEqual(np.diff(r, axis=1).max(), 0)
        self.assertGreater(r[0, 1, 30, 34], r[0, 1, 30, 30])
        np.testing.assert_array_equal(r[1], uniform[1])
        self.assertTrue(np.isfinite(r).all())
        with self.assertRaises(ValueError):
            structure.localize(p, obs, 1.0, rank=True)

    def test_tail_distribution_and_censoring(self) -> None:
        pred = torch.tensor(decoder.TAIL_WEIGHTS)[None, :, None, None].log()
        q = decoder.exceedance(pred)
        torch.testing.assert_close(q.view(4), torch.tensor([0.5, 0.25, 0.125, 0.0625]))
        y = torch.tensor([[[[-128.0, -32.0, 28.0, 45.0]]]])
        c = torch.tensor([[[[28.0, 28.0, 28.0, 50.0]]]])
        t, m = train.intensity_targets(y, c)
        torch.testing.assert_close(t[0, :, :, 3], torch.ones((4, 1)))
        torch.testing.assert_close(m[0, :, 0, 2], torch.tensor([1.0, 1.0, 0.0, 0.0]))
        self.assertFalse(m[:, :, :, 0].any())
        y = y.repeat(2, 1, 12, 4)
        c = c.repeat(2, 1, 12, 4)
        raw = pred.repeat(2, 1, 12, 16).requires_grad_()
        loss = train.distribution_loss(raw, y, c, 0.3, 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertFalse(raw.grad[:, :, :, ::4].any())
        self.assertFalse(raw.grad[:, 2:, :, 2::4].any())

    def test_separate_levels_preserve_nesting(self) -> None:
        p = np.array(
            [
                [0, 0.5, 0.56, 0.58, 0.7],
                [0, 0.12, 0.25, 0.3, 0.4],
                [0, 0.035, 0.08, 0.125, 0.15],
                [0, 0.01, 0.012, 0.02, 0.0625],
            ],
            "f",
        )[:, None]
        levels = (0.5, 0.25, 0.125, 0.0625)
        z = echo.distribution(p, levels)
        np.testing.assert_allclose(z, [[-32.0, 5.0, 20.0, 35.0, 45.0]])
        with self.assertRaises(ValueError):
            echo.distribution(p[::-1], levels)
        with self.assertRaises(ValueError):
            echo.Settings((1,), (levels[:3],), "distribution")
        with self.assertRaises(ValueError):
            echo.Settings((1,), (levels,), "distribution", moisture=0.5)
        c = structure.localize(p, np.full((1, 5), 20), 0.7, distribution=True)
        self.assertTrue((np.diff(c, axis=0) <= 0).all())
        self.assertGreater(c[3, 0, -1], p[3, 0, -1])

    def test_operating_points_are_exact_on_missing_and_clear_scans(self) -> None:
        y = np.full((2, 3, 28, 28), -32, "f")
        y[0, 0, 5:8, 6:8] = 45
        y[0, 2] = 28
        y[1, 1] = -128
        top = np.full((2, 3, 1, 1), 60, "f")
        top[0, 2] = 28
        scores = np.where(y >= 45, 0.8, 0.2).astype("f")
        scores[0, 2] = 0.7
        scores[1, 1] = 0.9
        q = distribution.skill(scores, y, top, 45, np.array([0.1, 0.5, 0.99]))
        self.assertEqual(tuple(q[1, :4]), (6, 6, 6, 0))
        self.assertAlmostEqual(q[1, 4] / q[1, 5], 1.0, places=6)
        self.assertEqual(q[2, 1], 0.0)
        self.assertGreater(q[2, 5], 0.0)
        self.assertGreater(q[0, 3], 0.0)
        empty = distribution.skill(scores * 0, y, top, 45, np.array([0.8]))
        self.assertAlmostEqual(empty[0, 5], q[2, 5], places=6)

    def test_placement_terms_use_only_supervised_events(self) -> None:
        x = torch.zeros((3, 3, 24, 24))
        x[:, :, :12, :12] = 1
        m = torch.ones_like(x)
        m[:, :, -6:] = 0
        perfect = train.placement_loss(x, x, m)
        self.assertAlmostEqual(float(perfect), 0.0, places=5)
        hidden = x.clone()
        hidden[:, :, -6:] = 1
        self.assertEqual(float(train.placement_loss(hidden, x, m)), float(perfect))
        self.assertGreater(float(train.placement_loss(1 - x, x, m)), 0.4)

    def test_conditional_probability_of_an_intense_echo(self) -> None:
        # All three conditional events have probability 1/2 after weighting.
        raw = torch.zeros((2, 4, 8, 8))
        raw[:, :3] = torch.tensor(decoder.CONDITIONAL)[None, :, None, None].log()
        out = decoder.interpret(raw, conditional=True)
        np.testing.assert_allclose(out[0, :, 0, 0].numpy(), [0.5, 0.25, 0.125, 30.0])
        self.assertTrue(torch.all(out[:, 0] >= out[:, 1]))
        self.assertTrue(torch.all(out[:, 1] >= out[:, 2]))

    def test_coast_clock_lock(self) -> None:
        p = np.zeros((4, 16, 16), "f")
        p[:3] = 0.80
        p[3] = 28
        cfg = echo.Settings(
            (2, 8), ((0.25, 0.3, 0.1), (0.3, 0.35, 0.14)), "ordinal", handover=True
        )
        base = np.full((16, 16), -32.0, np.float32)
        w = np.zeros_like(base)
        w[3:13, 2:14] = 1
        w[:, 8] = 0.7
        base[:, 3] = np.nan
        for h in (0, 19, 60, 84):
            np.testing.assert_array_equal(echo.compose(h, base, w, p, cfg), base)
        result = echo.compose(12, base, w, p, cfg)
        np.testing.assert_array_equal(result[w == 0], base[w == 0])
        self.assertTrue(np.isnan(result[:, 3]).all())
        self.assertGreaterEqual(result[7, 7], 35)
        self.assertGreater(result[7, 7], result[7, 8])
        self.assertLess(echo.compose(18, base, w, p, cfg)[7, 7], result[7, 7])
        clear = echo.compose(6, base, w, np.zeros_like(p), cfg)
        np.testing.assert_array_equal(clear, base)

    def test_masked_spectrum_cannot_impose_a_band(self) -> None:
        a = np.full((51, 51), 2.0, np.float32)
        valid = np.ones_like(a, bool)
        valid[7:25, 12:15] = False
        a[~valid] = 0
        self.assertLess(float(np.abs(structure.anomaly(a, valid)).max()), 0.001)
        p = np.full((4, 51, 51), 0.45, "f")
        evidence = np.zeros((51, 51), np.int8)
        changed = structure.localize(p, evidence, 2.0)
        np.testing.assert_allclose(p, changed, rtol=1e-6)
        evidence[:, 0:3] = 70
        evidence[:, 4:6] = -70
        adjusted = structure.localize(p, evidence, 1.0)
        np.testing.assert_array_equal(adjusted[3], p[3])
        self.assertGreater(adjusted[0, 0, 0], p[0, 0, 0])
        self.assertLess(adjusted[0, 0, 5], p[0, 0, 5])

    def test_nested_moisture_adjustments_match_single_case(self) -> None:
        rng = np.random.default_rng(38)
        prob = rng.uniform(0.02, 0.98, (2, 4, 64, 64)).astype("f")
        v = prob.copy()
        v[:, :3] = np.sort(prob[:, :3], axis=1)[:, ::-1]
        q = rng.random((2, 16, 16)).astype("f")
        batch = echo.moisture_support(v, q, 7, 0.82)
        single = echo.moisture_support(v[0], q[0], 7, 0.82)
        np.testing.assert_array_equal(batch[0], single)
        np.testing.assert_array_equal(batch[:, 3], v[:, 3])
        self.assertTrue(
            (batch[:, 0] >= batch[:, 1]).all() and (batch[:, 1] >= batch[:, 2]).all()
        )
        self.assertTrue(np.isfinite(batch).all())
        self.assertTrue((echo.moisture_support(v, q, 7, 0) == v).all())
        test = np.zeros((4, 8, 8), "f")
        test[:3] = 0.05
        wet = echo.moisture_support(test, np.ones((2, 2), "f"), 7, 1.0)
        dry = echo.moisture_support(test, np.zeros((2, 2), "f"), 7, 1.0)
        self.assertGreater(wet[2, 4, 4], dry[2, 4, 4])

    def test_rotation_preserves_scalar_and_vector_parity(self) -> None:
        image = np.ones((2, train.NF + train.NC), np.int8)
        y = np.arange(32).reshape((2, 1, 4, 4))
        select = np.array([True, False])
        d = image.copy()
        o = y.copy()
        train.rotate_half_turn(image, y, select)
        q = image[:, train.NF :].reshape(2, bands.COARSE, -1)
        self.assertEqual(q[0, 26, 0], 1)
        self.assertEqual(q[0, 6, 0], -1)
        self.assertEqual(q[0, 30, 0], -1)
        np.testing.assert_array_equal(image[1], d[1])
        np.testing.assert_array_equal(y[0, 0], o[0, 0, ::-1, ::-1])
        train.rotate_half_turn(image, y, select)
        np.testing.assert_array_equal(image, d)
        np.testing.assert_array_equal(y, o)

    def test_invalid_settings_and_data_do_not_silently_pass(self) -> None:
        for kw in [
            {"structure": -1},
            {"background": "other"},
            {"response": "bad"},
            {"moisture": float("nan")},
            {"handover": "true"},
        ]:
            with self.assertRaises(ValueError):
                echo.Settings((1,), ((0.1, 0.1, 0.1),), **kw)
        with self.assertRaises(ValueError):
            echo.Settings((1, 1), ((0.1, 0.2, 0.3), (0.1, 0.1, 0.1)))
        with self.assertRaises(ValueError):
            bands.encode(np.full((4, 2, 2), np.nan, "f"))
        with self.assertRaises(ValueError):
            echo.ordinal(np.full((4, 8, 8), np.nan, "f"), (0.2, 0.1, 0.05))

    def test_gradients_with_missing_and_saturated_observations(self) -> None:
        y = torch.full((3, 1, 32, 32), -128.0)
        y[1, :, 8:14] = 28
        y[2, :, 10:16] = 40
        ceil = torch.tensor([75.0, 28.0, 75.0])[:, None, None, None]
        t, v = train.supervision(y, ceil)
        self.assertEqual(float(v[0].sum()), 0)
        self.assertEqual(float(v[1, 2].sum()), 0)
        self.assertGreater(float(t[2, 2].sum()), 0)
        for conditional in (False, True):
            net = decoder.BandNet(8, conditional=conditional)
            z = net(
                torch.zeros((3, bands.FINE, 32, 32)),
                torch.zeros((3, bands.COARSE, 8, 8)),
            )
            loss = train.objective(z, y, ceil, 0.4, conditional=conditional)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(a.grad).all() for a in net.parameters()))


class RadarEvaluation(unittest.TestCase):
    def test_equal_area_cutoff_ties_against_all_possible_rankings(self) -> None:
        from itertools import combinations

        f = np.array([[[[40, 20, 20], [20, 10, 10], [0, 0, 55]]]], "f")
        valid = np.ones_like(f, bool)
        valid[..., 2, 2] = False
        wet = f >= 20
        wet[..., 1, 0] = wet[..., 2, 2] = False
        weight = valid / verify.box(valid, 3)
        target = verify.box(wet, 3) * weight
        num, den = verify.equal_area(f, valid, wet, weight, target, 3)
        possible = []
        for take in combinations([1, 2, 3], 2):
            a = np.zeros_like(f)
            a.ravel()[[0, *take]] = 1
            frac = verify.box(a, 3) * weight
            possible.append([(2 * target * frac).sum(), (target**2 + frac**2).sum()])
        np.testing.assert_allclose(
            [num.item(), den.item()], np.mean(possible, axis=0), rtol=1e-6
        )

    def test_equal_area_requires_localization_even_at_equal_hits(self) -> None:
        y = np.full((2, 1, 32, 32), -32, np.int8)
        y[:, 0, 8:14, 9:19] = 50
        o = windows.Radar(
            y, np.full((2, 1), 75), np.full((1, 32, 32), 30), np.ones((2, 1))
        )
        f = np.stack([y[1:], np.full_like(y[1:], 50), np.where(y[1:] > 0, 25, 20)])
        s = verify.summary(verify.verify(o, f).sum((0, 1))[None])
        self.assertEqual(s["45"]["hits"], [60, 60, 0])
        self.assertEqual(s["45"]["equal_fss33"][0], 1.0)
        self.assertLess(s["45"]["equal_fss33"][1], 0.50)
        self.assertEqual(s["45"]["equal_fss33"][2], 1.0)
        self.assertEqual(s["45"]["fss33"][2], 0.0)

    def test_false_alarm_units_and_missingness(self) -> None:
        obs = np.full((2, 1, 32, 32), -128, np.int8)
        a = obs[1, 0].reshape(-1)
        a[:1000] = -32
        a[1000:1004] = 15
        a[1004:1014] = 25
        f = np.full((3, 1, 1, 32, 32), -32.0, "f")
        f[:, 0, 0] = np.where(obs[1, 0] > -100, obs[1, 0], 65)
        f[2, 0, 0].reshape(-1)[:3] = 25
        f[2, 0, 0].reshape(-1)[1000:1004] = 25
        observed = windows.Radar(
            obs, np.full((2, 1), 75), np.full((1, 32, 32), 70), np.ones((2, 1))
        )
        score = verify.summary(verify.verify(observed, f).sum((0, 1))[None])
        k = score["20"]
        self.assertEqual(k["false_per_1000"], [0.0, 0.0, 3.0])
        self.assertEqual(k["valid"], [1014.0, 1014.0, 1014.0])
        self.assertEqual(k["hits"], [10.0, 10.0, 10.0])
        self.assertEqual(k["fss33"][0], 1.0)
        self.assertAlmostEqual(k["far_clear"][2], 3 / 13)
        self.assertAlmostEqual(k["far"][2], 7 / 17)
        self.assertIsNone(score["35"]["detection"][0])

    def test_gap_needs_opposing_echoes_at_same_site(self) -> None:
        a = np.zeros((2, 2, 48, 48), bool)
        a[0, 0, 21, 15] = True
        a[0, 1, 21, 27] = True
        a[1, 0, 21, [15, 27]] = True
        gap = verify.gaps(a, ~a)
        self.assertFalse(gap[0].any())
        self.assertTrue(gap[1, 0, 21, 21])
        self.assertFalse(gap[1, 0, 21, 28])

    def test_35_saturation_exclusion(self) -> None:
        obs = np.full((2, 1, 24, 24), 28, np.int8)
        o = windows.Radar(
            obs, np.full((2, 1), 28), np.zeros((1, 24, 24)), np.ones((2, 1))
        )
        f = np.full((3, 1, 1, 24, 24), 40.0, "f")
        s = verify.summary(verify.verify(o, f).sum((0, 1))[None])
        self.assertEqual(s["20"]["hits"][0], 576)
        self.assertEqual(s["35"]["valid"][0], 0)
        self.assertIsNone(s["35"]["far"][0])
        self.assertEqual(s["45"]["valid"][0], 0)
        self.assertIsNone(s["45"]["equal_fss33"][0])


class MoistureAndSpin(unittest.TestCase):
    def test_wind_sign_translation_and_vortex_recovery(self) -> None:
        y, x = np.indices((161, 161), dtype="f") - 80
        w = np.stack([y, -x]) * 0.075
        np.testing.assert_allclose(spin.curl(w), 0.15, atol=1e-6)
        np.testing.assert_allclose(spin.divergence(w), 0, atol=1e-7)
        pressure = 980 + 0.003 * (x * x + y * y)
        geos = spin.balanced(pressure, np.full_like(pressure, 0.3))
        self.assertLess(geos[1, 80, 95], 0)
        self.assertGreater(geos[0, 95, 80], 0)
        v = spin.rotational(np.exp(-(x * x + y * y) / 220), 36.0)
        self.assertGreater(v[0, 95, 80], 0)
        self.assertLess(v[1, 80, 95], 0)
        self.assertLess(np.abs(spin.divergence(v)).max(), 1e-5)
        self.assertLess(np.abs(v[:, 80, 80]).max(), 1e-4)
        self.assertLess(np.abs(spin.rotational(np.zeros_like(x), 20)).max(), 1e-8)
        flow = np.zeros((19, 2, motion.HEIGHT, motion.WIDTH), dtype="f")
        flow[:, 0] = 2
        flow[:, 1] = -1
        path = spin.transport(flow)
        np.testing.assert_allclose(path[18, 0], -36, atol=1e-5)
        np.testing.assert_allclose(path[18, 1], 18, atol=1e-5)

    def test_frontogenesis_gradient_and_balanced_lift(self) -> None:
        y, x = np.indices((61, 83), dtype="f")
        forcing, conv = spin.frontogenesis(x, np.stack([-x, y]))
        self.assertGreater(forcing.min(), 0)
        np.testing.assert_allclose(conv, 0)
        self.assertTrue((spin.frontogenesis(x, np.stack([x, -y]))[0] < 0).all())
        z = np.stack([np.full_like(x, 1500), np.full_like(y, 3000)])
        t = np.stack([np.full_like(x, 285), np.full_like(y, 277)])
        omega = moisture.q_ascent(z, t, np.full_like(x, 0.31))
        np.testing.assert_allclose(omega, 0, atol=1e-7)
        self.assertLess(spin.invert(np.ones_like(x), 12)[30, 40], 0)

    def test_saturation_solver_water_and_latent_heat(self) -> None:
        p = np.array([950, 925, 850, 700], dtype="f")
        t = np.array([292, 285, 270, 259], dtype="f")
        sat = moisture.thermo.mixing(t, p)
        q = np.array([0.5, 1.2, 0.8, 1.1], dtype="f") * sat
        l = np.array([1e-5, 0, 0.002, 0], dtype="f")
        a, b, c, d = moisture.adjust(t, q, l, p)
        np.testing.assert_allclose(q + l, b + c, atol=1e-8)
        np.testing.assert_allclose(
            t + moisture.HEAT * q, a + moisture.HEAT * b, atol=4e-5
        )
        self.assertTrue(np.all(c >= 0))
        self.assertLess(a[0], t[0])
        self.assertGreater(a[1], t[1])
        self.assertAlmostEqual(float(d[0]), -1e-5, places=8)
        np.testing.assert_allclose(b[1:], moisture.thermo.mixing(a, p)[1:], atol=1e-7)

    def test_subcloud_evaporation_and_dry_control(self) -> None:
        p = np.array([1000.0, 925.0, 850.0, 700.0])[:, None] * np.ones((1, 3))
        t = np.array([293.0, 287.0, 281.0, 270.0])[:, None] * np.ones((1, 3))
        q = moisture.thermo.mixing(t, p)
        q[:3, :2] *= 0.35
        q[3, 0] *= 0.5
        l = np.zeros_like(q)
        l[3, 1:] = 0.0005
        a, b, c, cond, evap, gross, rain, mass = moisture.exchange(t, q, l, p)
        self.assertAlmostEqual(cond[0], 0, places=9)
        self.assertEqual(rain[0], 0)
        self.assertGreater(gross[1], 0)
        self.assertGreater(evap[1], 0)
        self.assertGreater(rain[2], rain[1])
        np.testing.assert_allclose(
            ((l + q) * mass).sum(0), ((b + c) * mass).sum(0) + rain, atol=1e-8
        )
        np.testing.assert_allclose(
            t + q * moisture.HEAT, a + b * moisture.HEAT, atol=1e-8
        )
        with self.assertRaises(ValueError):
            moisture.exchange(t, q, l, p[::-1])

    def test_pressure_departure_is_upwind_and_bounded(self) -> None:
        p = np.array([[1000.0], [925.0], [850.0], [700.0]])
        a = np.array([[[10.0], [20.0], [30.0], [40.0]]])
        rise = moisture.vertical(a, p, np.full_like(p, -75))
        sink = moisture.vertical(a, p, np.full_like(p, 75))
        np.testing.assert_allclose(rise.ravel(), [10, 10, 20, 35])
        np.testing.assert_allclose(sink.ravel(), [20, 30, 35, 40])

    def test_future_motion_rejected(self) -> None:
        issue = windows.issue_hour("2022040706")
        with self.assertRaises(ValueError):
            spin.observed(
                {"clocks": np.full((6, 2), issue * 3600 + 1), "hours": issue}, issue
            )
        self.assertEqual(air.MOIST.start + len(moisture.FIELDS), air.CHANNELS)


class CoupledDynamics(unittest.TestCase):
    def test_inversion_decouples_common_and_shear_modes(self) -> None:
        y, x = np.indices((45, 49), dtype="f")
        q = np.exp(-((x - 22) ** 2 + (y - 24) ** 2) / 36)
        common, v = pv.invert(np.stack([q, q]), 7.0)
        np.testing.assert_allclose(common[0], spin.invert(q, pv.EXTERNAL), atol=2.0e-6)
        np.testing.assert_array_equal(v[0], v[1])
        self.assertLess(v[0, 1, 24, 25], 0.0)
        self.assertGreater(v[0, 0, 28, 22], 0.0)
        shear, u = pv.invert(np.stack([q, -q]), 7.0)
        np.testing.assert_allclose(shear[0], -shear[1])
        self.assertLess(abs(shear[0, 24, 22]), abs(common[0, 24, 22]))
        np.testing.assert_allclose(u[0], -u[1])
        with self.assertRaises(ValueError):
            pv.invert(np.stack([q, q]), 0)

    def test_analyzed_increment_recovers_nonshearing_solution(self) -> None:
        y, x = np.indices((45, 49), dtype="f")
        u = np.stack([0.1 * y, -0.1 * x])
        q = pv.initial(np.stack([u, u]), 8)
        np.testing.assert_allclose(q, 0.2, atol=4.0e-7)
        psi, _ = pv.invert(pv.initial(np.stack([u, 0 * u]), 8), 8)
        np.testing.assert_allclose(psi[1], 0, atol=3.0e-5)
        np.testing.assert_allclose(psi[0], spin.invert(q[0], pv.EXTERNAL), atol=4.0e-5)

    def test_vertical_shear_preserves_barotropic_gradient(self) -> None:
        env = np.zeros((2, 2, 40, 40), "f")
        env[0, 0] = 3
        env[0, 1] = 4
        f = np.full((40, 40), 0.3, "f")
        g = pv.gradients(env, f, 10)
        np.testing.assert_allclose(g[0, 0], 0.02)
        np.testing.assert_allclose(g[0, 1], -0.015)
        np.testing.assert_allclose(g.sum(0), 0, atol=1.0e-7)
        f += 0.001 * np.arange(40, dtype="f")[:, None]
        g = pv.gradients(env, f, 10)
        np.testing.assert_allclose(g.sum(0)[1], 0.002, atol=5.0e-8)

    def test_unperturbed_pv_and_thickness_tendency(self) -> None:
        x = motion.grid()[0]
        env = np.zeros((2, 2, *x.shape), "f")
        env[0, 0] = 3
        q = np.zeros((2, *x.shape), "f")
        zero = np.zeros_like(env)
        f, w = spin.environment()
        np.testing.assert_array_equal(pv.advance(q, env, zero, f, 30, w), q)
        np.testing.assert_array_equal(pv.lift_rate(q, q, env, zero, f, 30), 0)
        cold = q.copy()
        cold[0] = -1
        self.assertTrue((pv.lift_rate(q, cold, env, zero, f, 30) > 0).all())
        self.assertTrue((pv.lift_rate(q, -cold, env, zero, f, 30) < 0).all())


class Steering(unittest.TestCase):
    def test_marine_hydrostatic_thickness_and_gradient_wind(self) -> None:
        p = np.array([1000, 925, 850, 700.0])[:, None, None]
        t = np.full_like(p, 279.0)
        dry = gradient.hydrostatic(t, np.zeros_like(p), p)
        np.testing.assert_allclose(
            dry, moisture.thermo.RD * t[:3] * np.log(1000 / p[1:])
        )
        wet = gradient.hydrostatic(t, np.full_like(p, 0.005), p)
        self.assertTrue((wet > dry).all())
        with self.assertRaises(ValueError):
            gradient.hydrostatic(t, np.zeros_like(p), p[::-1])
        y, x = np.mgrid[-20:21, -20:21]
        f = np.full(x.shape, 0.31)
        uniform = gradient.gradient_wind(y.astype(float), f)
        np.testing.assert_allclose(uniform[0], spin.HOUR**2 / (spin.DX**2 * f))
        np.testing.assert_equal(uniform[1], 0)
        # An axisymmetric low has positive curl and subgeostrophic flow.
        geo = (x * x + y * y) * 0.18
        cyclonic = gradient.gradient_wind(geo, f)
        anti = gradient.gradient_wind(-0.5 * geo, f)
        self.assertTrue(np.isfinite(cyclonic).all())
        self.assertGreater(spin.curl(cyclonic)[20, 20], 0)
        self.assertGreater(cyclonic[0, 35, 20], 0)
        self.assertLess(cyclonic[0, 35, 20], 0.36 * 15 * uniform[0, 35, 20])
        self.assertGreater(abs(anti[0, 35, 20]), 0.18 * 15 * uniform[0, 35, 20])
        # The full anticyclonic case has a negative discriminant. It
        # must revert to the reference geostrophic speed.
        fast = gradient.gradient_wind(-geo, f)
        self.assertAlmostEqual(abs(fast[0, 35, 20]), 0.36 * 15 * uniform[0, 35, 20])

    def test_rain_alignment_prefers_correct_independent_translation(self) -> None:
        # A single isolated echo travels east 12 km per hour. The score
        # measures the displacement of two observed scans towards each other.
        m = rain_train
        r = torch.zeros(1, 19, m.N, 3, m.PIX, m.PIX)
        r[:, :, :, 2] = 1
        for i in range(19):
            r[:, i, :, :2, 14:20, 3 + i : 8 + i] = 1
        wind = torch.zeros(1, 19, 2, steering.NY, steering.NX)
        wind[:, :, 0] = 1
        grid = torch.from_numpy(m.lattice())
        dt = torch.ones(1, 18, m.N)
        correct = m.metric(m.alignment(wind, r, dt, grid))
        wrong = m.metric(m.alignment(-wind, r, dt, grid))
        torch.testing.assert_close(correct, torch.ones_like(correct))
        self.assertGreater(float((correct - wrong).min()), 0.08)
        self.assertEqual(m.alignment(wind, r * 0, dt, grid).count_nonzero(), 0)

    def test_rain_training_label_clocks_and_missing_reports(self) -> None:
        t0 = windows.issue_hour("2024020412")
        t = (np.arange(19)[:, None] + t0 + np.zeros((1, 5), int)) * 3600 - 100
        a = np.full((19, 5, 128, 128), 25, np.int8)
        t[2, 1] = 0
        z, dt = rain_train.labels(a, t, t0)
        self.assertFalse(z[2, 1].any())
        self.assertTrue((dt[1:3, 1] == 0).all())
        self.assertTrue((dt[:, 0] == 1).all())
        t[7, 2] += 101
        with self.assertRaises(ValueError):
            rain_train.labels(a, t, t0)

    def test_initial_rain_motion_is_convex_and_preserves_uniform_translation(
        self,
    ) -> None:
        with torch.no_grad():
            m = rain_motion.Motion(width=4).eval()
            c = torch.zeros(1, 6, air.CHANNELS, steering.CY, steering.CX)
            w = torch.zeros(1, 19, len(rain.PRIOR), 2, steering.NY, steering.NX)
            w[:, :, :, 0] = 1.5
            w[:, :, :, 1] = -2.5
            v, weights, adjust = m(c, w)
            torch.testing.assert_close(v, w[:, :, 0])
            torch.testing.assert_close(
                weights[0, 0, :, 20, 24], torch.tensor(rain.PRIOR)
            )
            self.assertEqual(adjust.count_nonzero(), 0)

    def test_inversion_and_conservative_mixing(self) -> None:
        q = np.zeros((64, 80), "f")
        q[21, 52] = 0.7
        q[32, 0] = -0.5
        z = balance.diffuse(q, 0.12)
        self.assertAlmostEqual(z.sum(), q.sum(), places=6)
        self.assertLess(z.max(), q.max())
        self.assertEqual(z[32, -1], 0)
        with self.assertRaises(ValueError):
            balance.diffuse(q, 0.251)
        w = balance.adjust(z, np.zeros_like(q))
        self.assertGreater(spin.curl(w)[21, 52], 0)
        self.assertLess(np.max(abs(spin.divergence(w)[3:-3, 3:-3])), 1e-5)

    def test_rigid_rotation_keeps_echo_shape(self) -> None:
        y, x = torch.meshgrid(torch.arange(36.0), torch.arange(48.0), indexing="ij")
        rigid = torch.stack([y - x + 4, -x - y + 2])[None]
        self.assertEqual(float(steering_train.distortion(rigid)), 0)
        stretch = torch.stack([4 * x, -0.8 * y])[None].requires_grad_()
        bad = steering_train.distortion(stretch)
        self.assertGreater(float(bad.detach()), 0)
        bad.backward()
        self.assertTrue(torch.isfinite(stretch.grad).all())

    def test_training_only_placement_ignores_coverage_and_masks(self) -> None:
        y = torch.zeros((2, 1, 32, 32))
        y[0, 0, :10, 20:30] = 40
        y[0, 0, 20:30, :10] = 20
        y[1] = -128
        prev = torch.zeros_like(y)
        prev[:, :, 16:] = 25
        t, m = train.intensity_targets(y, torch.full((2, 1, 1, 1), 75))
        p = t.clone() * 0.6

        def score(q: torch.Tensor) -> torch.Tensor:
            return train.location_loss(q, t, m, prev)

        base = score(p)
        self.assertLess(abs(float(base)), 1e-4)
        self.assertGreater(float(score(p.flip(-1))), float(base) + 1)
        p[1] = 0.93
        self.assertAlmostEqual(float(base), float(score(p)), places=6)
        self.assertAlmostEqual(float(base), float(score(1.5 * p)), places=4)
        raw = torch.randn(2, 4, 32, 32, requires_grad=True)
        score(decoder.exceedance(raw)).backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertEqual(raw.grad[1].count_nonzero(), 0)
        self.assertGreater(raw.grad[0].count_nonzero(), 0)

    def test_constant_velocity_with_source_age_and_gradient(self) -> None:
        wind = torch.zeros(1, 19, 2, steering.NY, steering.NX)
        wind[:, :, 0] = 1.5
        wind[:, :, 1] = -0.4
        wind.requires_grad_()
        path = steering_train.trace(wind, torch.tensor([0.12]))
        for j, h in enumerate(fronts.LEADS):
            target = torch.tensor([-1.5, 0.4]) * (h + 0.12)
            torch.testing.assert_close(path[j, :, 32, 48], target, atol=3e-5, rtol=0)
        path[0, 0, 32, 48].backward()
        self.assertTrue(torch.isfinite(wind.grad).all())
        self.assertAlmostEqual(float(wind.grad.sum()), -3.12, places=4)
        self.assertEqual(wind.grad[:, 4:].count_nonzero(), 0)

    def test_zero_initial_velocity_and_independent_moisture_switch(self) -> None:
        np.testing.assert_allclose(steering.knots().sum(1), 1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(381)
            net = steering.Velocity(8, omit_water=True).eval()
            ctx = torch.randn(1, 6, air.CHANNELS, steering.CY, steering.CX)
            v, g = net(ctx)
            self.assertEqual(v.count_nonzero(), 0)
            self.assertGreater(g.abs().max(), 0)
            ctx[:, :, air.MOIST] = 0
            torch.testing.assert_close(net(ctx)[1], g, rtol=0, atol=0)
            net.movement[-1].bias.fill_(15)
            v, _ = net(ctx)
            self.assertAlmostEqual(float(v.max()), 2.1, places=5)
            self.assertEqual(v[..., 0].count_nonzero(), 0)

    def test_decoder_excludes_both_wet_and_water_when_requested(self) -> None:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(383)
            net = decoder.BandNet(
                8, water=True, omit_wet=True, omit_water=True, distribution=True
            ).eval()
            x = torch.randn(2, bands.FINE, 32, 32)
            y = torch.randn(2, bands.COARSE + moisture.CHANNELS, 8, 8)
            a = net.forecast(x, y)
            y[:, 14] = 50
            y[:, bands.COARSE :] = -50
            torch.testing.assert_close(net.forecast(x, y), a, rtol=0, atol=0)
            net.omit_water = False
            self.assertGreater(float((net.forecast(x, y) - a).abs().max()), 1e-7)


class TrainingPackets(unittest.TestCase):
    def test_compact_and_mapped_packs_are_identical(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(examples, "NF", 4),
            patch.object(examples, "NC", 2),
        ):
            base = Path(d)
            x = np.arange(18 * examples.N * 6, dtype=np.int8).reshape(18, examples.N, 6)
            for suffix in (".npz", ".npy"):
                p = base / ("2025010112" + suffix)
                examples.write_pack(p, x)
                np.testing.assert_array_equal(examples.read_pack(p), x)
            with self.assertRaises(ValueError):
                examples.inputs(base, 2025)
            examples.write_pack(p, x[:2])
            with self.assertRaises(ValueError):
                examples.read_pack(p)

    @staticmethod
    def packet(stamp: str, *, wrong: int = 0) -> bytes:
        payload = io.BytesIO()
        np.savez_compressed(
            payload,
            issue=windows.issue_hour(stamp) + wrong,
            wind=np.zeros((19, 2, 144, 112), dtype=np.int16),
        )
        out = io.BytesIO()
        transfer.send(out, "models.json", b'{"hashes":["a"]}')
        transfer.send(out, stamp + ".npz", payload.getvalue())
        transfer.send(out, "end", b"1")
        return out.getvalue()

    def test_transfer_rejects_future_year_wrong_clock_and_partial_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            good = self.packet("2025010112")
            for bad in (
                self.packet("2026010112"),
                self.packet("2025010112", wrong=1),
                good[: len(good) // 2],
                good.replace(b"PK", b"PP", 1),
            ):
                with self.assertRaises(ValueError):
                    transfer.receive(io.BytesIO(bad), base, winds=True)
                self.assertFalse(list(base.glob("*.npz")))
            self.assertEqual(transfer.receive(io.BytesIO(good), base, winds=True), 1)
            self.assertEqual(len(list(base.glob("*.npz"))), 1)


class RainPhysics(unittest.TestCase):
    def test_fallout_conserves_water_and_moistens_dry_air(self) -> None:
        w = np.array([[-2.0, 0.0, 0.3], [1.0, 2.0, 1.0]])
        changed, through, evaporated = reservoir.fallout(w)
        np.testing.assert_allclose(changed.sum(0) + through, w.sum(0))
        self.assertGreater(evaporated[0], 0)
        self.assertEqual(through[0], 0)
        self.assertEqual(evaporated[2], 0)
        with self.assertRaises(ValueError):
            reservoir.fallout(w, dt=0)

    def test_saturation_adjustment_and_stretch(self) -> None:
        temp, p = np.full(3, 280.0), np.full(3, 850.0)
        q = reservoir.thermo.mixing(temp, p)
        w, slope = reservoir.saturation(temp, q * np.array([0.9, 1, 1.1]), p)
        np.testing.assert_array_equal(np.sign(w), [-1, 0, 1])
        self.assertTrue((slope > 0).all())
        with self.assertRaises(ValueError):
            reservoir.saturation(temp, q * np.nan, p)
        y, x = np.indices((12, 12), dtype="f")
        d = np.stack([-y - x, x - y]) * motion.STRIDE
        np.testing.assert_allclose(reservoir.scale(d), 1)
        np.testing.assert_allclose(
            reservoir.scale(np.stack([-2 * x, 0 * y]) * motion.STRIDE), 100
        )

    def test_column_moment_is_positive_bounded_and_masked(self) -> None:
        q = liquid.moment(
            torch.tensor([-128.0, 1.0, 5.0, 20.0, 35.0, 45.0, 70.0])
        ).numpy()
        np.testing.assert_array_equal(q[:2], 0)
        self.assertTrue((np.diff(q[1:6]) > 0).all())
        self.assertEqual(q[-2], q[-1])
        self.assertAlmostEqual(q[4] / q[3], 10 ** (1.5 * 4 / 7), places=5)
        sat = np.ones((40, 40), "f") * 0.15
        radar = np.zeros((2, 40, 40), "f")
        np.testing.assert_array_equal(liquid.combine(sat, radar), sat)
        radar[1] = 1
        radar[0, 12, 24] = 1.75
        result = liquid.combine(sat, radar)
        self.assertAlmostEqual(result[12, 24], q[4], places=6)
        self.assertEqual(result[20, 20], 0)

    def test_radar_clocks_align_before_merging(self) -> None:
        issue = 123456
        times = np.array([[0, 0], [issue * 3600 - 900, issue * 3600 - 300]])
        frames = np.full((2, 2, 10, 10), -128, np.int8)
        frames[1, 0, 4, 3] = 35
        frames[1, 1, 5, 5] = 20
        raw = motion.LaunchRadar(
            frames, times, np.array([[geo.NORTH + 5, geo.WEST + 7]] * 2)
        )
        with patch.object(geo, "HEIGHT", 28), patch.object(geo, "WIDTH", 32):
            speed = np.zeros((2, 28, 32), "f")
            speed[0] = 12
            z, valid = liquid.synchronize(raw, issue, speed)
            self.assertAlmostEqual(z[9, 13], 1.75)
            self.assertAlmostEqual(z[10, 13], 1)
            self.assertEqual(valid.sum(), 2)
            times[1, 0] = issue * 3600 + 1
            with self.assertRaises(ValueError):
                liquid.synchronize(raw, issue, speed)

    def test_hydro_cannot_leak_a_future_hour_into_earlier_output(self) -> None:
        feed = object.__new__(hydro.Hydro)
        feed.physics = iter(range(1, 19))
        feed.at = 0
        feed.advance(3)
        self.assertEqual(feed.layer, 3)
        feed.advance(3)
        self.assertEqual(feed.layer, 3)
        for h in (2, 0, 19):
            with self.assertRaises(ValueError):
                feed.advance(h)


@unittest.skipUnless(shutil.which("c++"), "requires a native C++17 compiler")
class OutflowPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.kernel = outflow.Kernel(build.build(Path(tmp.name)))

    def setUp(self) -> None:
        self.s = np.zeros((7, 41, 41), "f")
        self.a = np.zeros((9, 41, 41), "f")
        self.a[3] = 576

    def test_no_seed_no_spontaneous_echo(self) -> None:
        for _ in range(18):
            report = self.kernel.advance(self.s, self.a)
            self.assertFalse(report.any())
        self.assertFalse(self.s.any())

    def test_phase_transfer_in_closed_static_column(self) -> None:
        self.s[3, 20, 20] = 0.25
        self.s[4, 20, 20] = 0.12
        self.s[5, 20, 20] = 0.17
        report = self.kernel.advance(self.s, self.a, cool=0, warm=0)
        self.assertAlmostEqual(report[1].sum(), 0.17, places=6)
        self.assertGreater(report[0].sum(), 0)
        self.assertAlmostEqual(self.s[3:5].sum() + report[:2].sum(), 0.37, places=6)
        self.assertFalse(self.s[:3].any())

    def test_no_initial_rain_can_generate_a_band_and_a_cold_outflow(self) -> None:
        self.a[3] = 100
        self.a[4, 16:25, 18:23] = 12.0
        self.a[5] = 0.02
        self.s[5] = 0.03
        self.a[7] = 0.03
        dry = self.s.copy()
        self.kernel.advance(dry, self.a, warm=0, cool=0)
        rep = self.kernel.advance(self.s, self.a)
        self.assertGreater(rep[0].sum(), 0)
        self.assertGreater(rep[1].sum(), 0)
        self.assertTrue(np.any(self.s[:3]))
        self.assertFalse(np.any(dry[:3]))
        np.testing.assert_array_equal(self.s[:3, :, [0, -1]], 0)
        np.testing.assert_array_equal(self.s[:3, [0, -1], :], 0)
        self.a[4] = 0
        self.a[2] = 1.1e-4
        for _ in range(17):
            self.kernel.advance(self.s, self.a)
        self.assertTrue(np.isfinite(self.s).all())

    def test_native_guard(self) -> None:
        for a in (self.a[:7], self.a.copy().astype("d"), self.a[:, :, ::-1]):
            with self.assertRaises(ValueError):
                self.kernel.advance(self.s, a)
        with self.assertRaises(ValueError):
            self.kernel.advance(self.s, self.a, warm=-1)
        self.a[3, 6, 7] = 577
        with self.assertRaises(ValueError):
            self.kernel.advance(self.s, self.a)


if __name__ == "__main__":
    unittest.main()
