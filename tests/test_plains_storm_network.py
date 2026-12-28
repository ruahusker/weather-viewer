"""Regress clocks, geography, conserved fields and the private r29a control."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.fart_analysis import moist
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import (
    archive,
    cases,
    dataset,
    diagnose,
    evaluation,
    evidence,
    examples,
    fit,
    legacy,
    network,
    physics,
    portion,
    predict,
    product,
    radar,
    recount,
    reference,
    render,
    reserve,
    review,
    score,
    signals,
    spatial,
    targets,
    weather,
)


class CalendarTest(unittest.TestCase):
    def test_parallel_positions_reconstruct_the_original_calendar(self) -> None:
        info = {"cases": [{"issue": t} for t in range(1, 25)]}
        order = cases.launches(info)
        one = portion.selection(info, list(range(1, 11)), "m1-prefix")
        two = portion.selection(info, list(range(24, 10, -2)), "m5-even")
        three = portion.selection(info, list(range(23, 10, -2)), "m5-odd")
        self.assertEqual(
            one
            + [x for pair in zip(three[::-1], two[::-1], strict=True) for x in pair],
            order,
        )
        for bad in ([], [0], [-2], [1, 25], [1, 1]):
            with self.assertRaises(ValueError):
                portion.selection(info, bad, "m5-even")
        with self.assertRaises(ValueError):
            portion.selection(info, [1], "../other")

    def test_calendar_cannot_depend_on_observations(self) -> None:
        t = 482202
        jobs = [("DDC", t, 36, 3), ("OAX", t, 13, 3), ("DDC", t + 4, 49, 3)]
        self.assertEqual(cases.choose_issues(jobs), [t])
        self.assertEqual(cases.choose_issues(jobs[::-1]), [t])
        with self.assertRaises(ValueError):
            cases.choose_issues([("OAX", t, 25, 2)])

    def test_no_repeated_leads(self) -> None:
        leads = cases.add_leads([13], np.random.default_rng(1), Counter())
        self.assertEqual(len(leads), 7)
        self.assertTrue(np.all(np.diff(leads) >= 3))
        self.assertEqual(leads[0], 13)

    def test_test_windows_avoid_previous_hours(self) -> None:
        t = 491210
        blocked = {t + h: set() for h in (21, 29, 41, 55)}
        allowed = {
            s: frozenset()
            for s in range(t + 13, t + 59)
            if not any(i in blocked for i in range(s, s + 3))
        }
        _, slots = reserve.windows(
            t, allowed, blocked, Counter(), np.random.default_rng(5)
        )
        self.assertTrue(np.all(np.diff(slots) >= 3))
        self.assertGreaterEqual(sum(h >= 36 for h in slots), 4)
        self.assertFalse({t + h + k for h in slots for k in range(3)} & blocked.keys())

    def test_reject_unsealed_labels(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(cases, "load", return_value={}),
            self.assertRaisesRegex(ValueError, "seal"),
        ):
            radar.labels(Path(d), "reserve", "bad", "bad", None)

    def test_duplicate_scans_and_shifted_issues_rejected(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(cases, "center", return_value=(12, 3)),
        ):
            t = 482202
            root = Path(d)
            row = {"issue": t, "lead": 17, "sites": ["DDC"]}
            pin = cases.save(root, "fit", [row], {})
            info = cases.load(root, "fit", pin)
            self.assertEqual(cases.pairs(info, t), [("DDC", 17)])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                cases.save(root, "fit", [row, dict(row, lead=18)], {})
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                cases.load(root, "fit", "0" * 64)
            z = {
                "method": "a",
                "issue": t,
                "lead": [17],
                "site": ["DDC"],
                "at": [[12, 3]],
            }
            archive.aligned(z, info, t, "a")
            for mod in ({"lead": [18]}, {"issue": t - 1}, {"at": [[11, 3]]}):
                with self.assertRaises(ValueError):
                    archive.aligned({**z, **mod}, info, t, "a")

    def test_broken_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "receipt.json"
            f.write_text('{"count":1}')
            pin = digest(f)
            f.write_text('{"count":2}')
            with self.assertRaises(ValueError):
                archive.read(f, pin)


class NativeTest(unittest.TestCase):
    def test_all_parities(self) -> None:
        mask = np.ones((130, 140), bool)
        at = np.asarray([(y, x) for y in (112, 113) for x in (128, 129)])
        ids, origin = physics.addresses(mask, at)
        for a, p, offset in zip(at, ids, origin, strict=True):
            target = np.indices((128, 128)) + a[:, None, None] - 64
            ii, jj = weather.lattice(tuple(a))
            native = 2 * np.array(np.unravel_index(p, mask.shape)) + 1
            np.testing.assert_array_equal(native[:, 8:-8, 8:-8], target[:, ii, jj])
            np.testing.assert_array_equal(native[:, 0, 0], offset)
        self.assertEqual(ids.shape, (4, 80, 80))

    def test_unsupported_is_never_a_neighbor(self) -> None:
        mask = np.ones((5, 6), bool)
        mask[0, 0] = False
        ix, _ = physics.addresses(mask, np.array([[1, 1]]))
        self.assertEqual(np.sum(ix >= 0), 29)
        self.assertEqual(ix[0, 40, 40], -1)
        self.assertEqual(ix[0, 40, 41], 0)

    def test_flux_direction_and_units(self) -> None:
        # A one-dimensional domain. Water enters the middle column from the west.
        state = np.zeros((3, 12, 6), dtype="f")
        state[:, :, 0] = 300
        state[:, :, 1] = 0.01
        state[0, :, 4] = 2
        state[1, :, 4] = 1
        mesh = SimpleNamespace(nb=np.array([[1, 0, 0, 0], [2, 0, 1, 1], [2, 1, 2, 2]]))
        z = SimpleNamespace(
            state=state,
            mass=np.full(3, 750.0, "f"),
            mesh=mesh,
            history=np.zeros((3, len(moist.OUTPUT)), "f"),
        )
        result = physics.state_features(z, np.array([[1, -1]]))
        out = dict(zip(physics.FEATURES, result[0, 0].tolist(), strict=True))
        self.assertAlmostEqual(out["low_convergence"], 0.6, places=3)
        self.assertAlmostEqual(out["low_moisture_convergence"], 6.0, places=2)
        self.assertEqual(out["steer_u"], 1.5)
        self.assertEqual(out["steer_v"], 0)
        self.assertFalse(result[0, 1].any())

    def test_missing_850mb_is_hidden(self) -> None:
        f = SimpleNamespace(mask=np.ones((128, 128), bool))
        f.scatter = lambda a: a.reshape(128, 128, -1)
        n = 128 * 128
        ground = np.zeros((n, 6), dtype="f")
        upper = np.ones((n, 8, 5), dtype="f")
        ground[:, 0] = 810.0
        ground[:, 5] = 2000.0
        upper[:, :, 4] = np.array(
            [700.0, 1500.0, 3000.0, 5400.0, 7000.0, 8900.0, 10500.0, 11500.0]
        )
        x = np.ones((128, 128, 14), dtype="f2")
        a = weather.project(f, (104, 125), x, (ground, upper, ()))
        for name in ("t850", "rh850", "u850", "v850", "shear"):
            self.assertTrue(np.isnan(a[..., weather.FIELDS.index(name)]).all())
        self.assertTrue(np.isfinite(a[..., weather.FIELDS.index("rh700")]).all())
        self.assertTrue(np.all(x == 1))

    def test_only_late_hours_and_identical_weather(self) -> None:
        x = np.zeros((128, 128, 14), dtype="f")
        with self.assertRaises(ValueError):
            reference.context(x, 482202, 12)
        (_, support), _ = reference.context(x, 482202, 13)
        self.assertFalse(support.any())
        self.assertFalse(x.any())


class StormLearningTest(unittest.TestCase):
    def test_local_loss_rewards_placement_and_ignores_uniform_coverage(self) -> None:
        t = torch.zeros(3, len(targets.NAMES), 12, 12)
        t[:2, 0] = 1
        t[0, 2, :, :6] = 1
        t[1, 2, :, 6:] = 0.5
        t[1, 0, :, 6:] = 0.5
        p = (t[:, 2] > 0).float() * 0.5
        good = fit.spatial_loss(p, t).item()
        self.assertLess(good, 0)
        self.assertAlmostEqual(fit.spatial_loss(p + 0.3, t).item(), good, places=6)
        self.assertAlmostEqual(fit.spatial_loss(p * 0 + 0.2, t).item(), 0, places=6)
        self.assertGreater(fit.spatial_loss(0.5 - p, t).item(), 0)
        self.assertEqual(fit.spatial_loss(p[2:], t[2:]).item(), 0)
        # Give each scene exactly its own wet frequency everywhere.
        p[0] = 0.5
        p[1] = 1 / 3
        self.assertAlmostEqual(fit.spatial_loss(p, t).item(), 0, places=6)

    def test_local_loss_differentiates_only_measured_locations(self) -> None:
        p = torch.full((1, 16, 16), 0.06, requires_grad=True)
        t = torch.zeros(1, len(targets.NAMES), 16, 16)
        t[:, 0, 2:-2, 2:-2] = 1
        t[:, 2, 2:-2, 2:8] = 1
        fit.spatial_loss(p, t).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertFalse(p.grad[t[:, 0] == 0].any())
        self.assertLess(p.grad[0, 6, 4].item(), 0)
        self.assertGreater(p.grad[0, 6, 12].item(), 0)
        self.assertAlmostEqual(p.grad.sum().item(), 0, places=6)
        with self.assertRaises(ValueError):
            fit.spatial_loss(p[:, :3], t)

    def test_dissipation_is_not_motion(self) -> None:
        y = np.full((3, 128, 128), -32.0, "f")
        y[0, 40:72, 30:48] = 25
        y[1, 40:72, 50:68] = 25
        flow = np.zeros((3, 64, 64, 2), "f")
        flow[..., 0] = 10
        out = targets.make(y, flow, (19, 41))
        event = dict(zip(targets.NAMES, out[1, 26, 30].tolist(), strict=True))
        self.assertEqual(event["fixed_start"], 1)
        self.assertEqual(event["flow_keep"], 1)
        self.assertEqual(event["flow_start"], 0)
        self.assertEqual(out[2, ..., 16].sum(), 0.0)
        self.assertGreater(out[2, ..., 13].sum(), 0.0)

    def test_missing_is_not_dry(self) -> None:
        y = np.full((3, 128, 128), np.nan, "f")
        y[1, :, 16:64] = 27
        y[2, :, 20:72] = -32
        flow = np.zeros((3, 64, 64, 2), "f")
        out = targets.make(y, flow, (19, 41))
        self.assertFalse(out[0].any())
        self.assertGreater(out[1, ..., 2].sum(), 0.0)
        self.assertFalse(out[1, ..., 5:].any())
        self.assertGreater(out[2, ..., 7].sum(), 0.0)
        self.assertFalse(out[2, ..., 10].any())
        self.assertEqual(out[1, 23, 32, 0], 0.25)
        np.testing.assert_array_equal(out[..., 5:11], out[..., 11:])

    def test_current_observation_cannot_affect_forecast(self) -> None:
        w = np.ones((5, 64, 64, len(weather.FIELDS)), "f2")
        p = np.ones((5, 80, 80, len(physics.FEATURES)), "f2")
        mask = np.ones((80, 80), bool)
        x, v = signals.features(w, p, mask, (401, 772), 482202, 24)
        p[3:] = 3
        w[3:] = 3
        b, s = signals.features(w, p, mask, (401, 772), 482202, 24)
        np.testing.assert_array_equal(x[0], b[0])
        np.testing.assert_array_equal(v[0], s[0])
        self.assertGreater(np.max(abs(x[1] - b[1])), 0)
        self.assertEqual(x.shape, (3, 64, 64, signals.WIDTH))

    def test_upwind_point_and_outside_domain(self) -> None:
        z = np.ones((5, 64, 64, 2), "f")
        z[:, 32:, :, 0] = 0
        z[2, 33, 32, 0] = 1
        valid = np.ones(z.shape[:3], bool)
        v = np.zeros((5, 64, 64, 2), "f")
        v[..., 1] = 3
        a = signals.track(z, v, valid, 2, (0, 1), 0)
        self.assertEqual(a[33, 32, 1], 0.0)
        self.assertEqual(a[0, 32, 0], 0.0)
        self.assertEqual(a[4, 32, 0], 1.0)
        self.assertEqual(a[4, 32, 3], 0.0)

    def test_location_control_conserves_feature_histogram(self) -> None:
        w = signals.WIDTH_WX
        a = (
            np.random.default_rng(12)
            .normal(size=(3, 16, 16, signals.WIDTH))
            .astype("f")
        )
        key = w + len(physics.FEATURES) + 2
        a[..., key] = 1
        a[:, :4, :, key] = 0
        b = signals.exchange(a)
        np.testing.assert_array_equal(a[..., :w], b[..., :w])
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        np.testing.assert_array_equal(a[:, 4:12, ::-1, w:][:, ::-1], b[:, 4:12, :, w:])
        np.testing.assert_array_equal(a, signals.exchange(b))

    def test_ablation_and_probability_constraints(self) -> None:
        torch.manual_seed(26)
        alone = network.Development(False, width=8).eval()
        torch.manual_seed(26)
        full = network.Development(True, width=8).eval()
        self.assertEqual(network.parameters(alone), network.parameters(full))
        a = torch.randn(3, signals.WIDTH, 16, 16)
        b = a.clone()
        b[:, signals.WIDTH_WX :] = 0.0
        with torch.no_grad():
            self.assertTrue(torch.equal(alone(a), full(b)))
            self.assertTrue(torch.equal(alone(a), alone(b)))
            self.assertFalse(torch.equal(full(a), full(b)))
            pr = network.prediction(full(a))
            self.assertEqual(pr.shape[1], len(network.NAMES))
            self.assertTrue(torch.all(pr[:, 0] >= pr[:, 1]))
            self.assertTrue(torch.all(pr[:, 1] >= pr[:, 2]))
            self.assertTrue(torch.all((pr[:, 3] >= 20) & (pr[:, 3] <= 45)))
            mass = 0.5 * pr[:, -1] + 0.25 * (pr[:, 4:7].sum(1) + pr[:, 8:11].sum(1))
            torch.testing.assert_close(pr[:, 1], mass)

    def test_no_missing_area_gradient_and_formation_gradient(self) -> None:
        y = torch.zeros(2, len(targets.NAMES), 8, 8)
        raw = torch.zeros(2, network.OUTPUT, 8, 8, requires_grad=True)
        y[1, :3] = 1.0
        y[1, 5] = 1.0
        y[1, 8] = 1.0
        loss = network.loss(raw, y)
        loss.backward()
        self.assertEqual(float(raw.grad[0].abs().sum()), 0.0)
        self.assertLess(float(raw.grad[1, 0].sum()), 0.0)
        self.assertLess(float(raw.grad[1, 7].sum()), 0.0)
        self.assertEqual(float(raw.grad[1, 9].sum()), 0.0)


class WeatherSplits(unittest.TestCase):
    def test_disjoint_pilots_cannot_change_final_or_extra_data(self) -> None:
        days = [42, 17, 101, 38]
        self.assertEqual(examples.pilot_dates(days, 3, None), [42, 17, 101])
        self.assertEqual(examples.pilot_dates(days, 3, [1, 3, 4]), [42, 101, 38])
        for bad in ([], [0, 1, 2], [1, 1, 2], [2, 1, 3], [1, 2, 5]):
            with self.assertRaises(ValueError):
                examples.pilot_dates(days, 3, bad)
        for cohort, number, receipt in (
            ("extra", 3, None),
            ("fit", 3, "sealed"),
            ("fit", 0, None),
        ):
            with self.assertRaisesRegex(ValueError, "2025 pilots"):
                examples.manifest(
                    Path("."), cohort, "p", "l", number, receipt, [1, 2, 3]
                )

    def test_days_and_wet_or_dry_coverage(self) -> None:
        d = np.array([482202, 482410, 482622, 482832])
        lookup = examples.split(d.tolist(), 2)
        self.assertEqual(lookup, examples.split(d[::-1].tolist(), 2))
        folds = np.array([lookup[t] for t in d])
        db = examples.Examples(
            np.zeros(8),
            np.zeros(8),
            np.repeat(d, 2),
            np.tile([13, 55], 4),
            np.arange(8) != 2,
            np.repeat(folds, 2),
        )
        train, val = db.indices(0)
        np.testing.assert_array_equal(train, [3, 6, 7])
        np.testing.assert_array_equal(val, [0, 1, 4, 5])
        self.assertFalse(set(db.issue[train]) & set(db.issue[val]))

    def test_bad_calendar(self) -> None:
        with self.assertRaises(ValueError):
            examples.split([482202, 482301], 2)
        for name in ("reserve", "audit", "other"):
            with self.assertRaises(ValueError):
                dataset.training_only(name)
            with self.assertRaises(ValueError):
                examples.Examples.load(Path("."), {"fit": {}, "extra": {}, name: {}}, 3)

    def test_bad_experiment(self) -> None:
        with self.assertRaises(ValueError):
            fit.work(Path("."), "../label")
        with self.assertRaises(ValueError):
            product.folder(Path("."), "extra", "bad")
        with self.assertRaises(ValueError):
            predict.infer(np.ones((1, 4, 64, 64, 119), "f"), 1, {})

    def test_unmatched_sources(self) -> None:
        with self.assertRaises(ValueError):
            predict.validate_sources(
                Path("."), "trial", {"42": "a"}, {"42": "b"}, {"15": "c"}
            )


class ConditioningTest(unittest.TestCase):
    def test_real_alignment_integer_types(self) -> None:
        p = np.zeros((64, 64, len(network.NAMES)), "f2")
        p[32, 32, 0] = 1.0
        mask = np.ones((128, 128), bool)
        for center in (
            np.array([120, 451], dtype="i4"),
            np.array([723, 212], dtype="i8"),
        ):
            coords = targets.coarse_positions(tuple(center))
            self.assertEqual(coords.dtype, np.float32)
            expanded = render.expand(p, mask, tuple(center))
            np.testing.assert_array_equal(expanded[weather.lattice(tuple(center))], p)
            self.assertEqual(expanded[..., 0].sum(), 4.0)

    def test_no_dilution_near_geographic_mask(self) -> None:
        p = np.ones((64, 64, len(network.NAMES)), "f2")
        mask = np.ones((128, 128), bool)
        mask[:, :63] = False
        a = render.expand(p, mask, (55, 21))
        self.assertTrue((a[mask] == 1).all())
        self.assertFalse(a[~mask].any())

    def test_dry_initiation_reaches_generator_before_sampling(self) -> None:
        x = np.zeros((128, 128, 14), "f")
        prior = np.full((128, 128), -32.0, "f")
        guide = np.zeros((128, 128, len(network.NAMES)), "f")
        guide[..., 3] = 28.0
        guide[:, :64, :3] = [0.72, 0.48, 0.1]
        mask = np.ones(prior.shape, bool)
        cfg = render.Recipe()
        terms = render.forcing(guide, mask, 36, cfg)
        condition, support = render.condition(x, prior, 36, terms)
        self.assertTrue((support[:, :, :48] > 0.85).all())
        self.assertTrue((condition[0, :, :48] > 0).all())
        self.assertFalse(support[:, :, 76:].any())
        self.assertFalse(x.any())
        self.assertTrue((prior == -32).all())
        self.assertFalse(render.forcing(guide, mask, 15, cfg)[0].any())

    def test_growth_inhibition_is_continuous_and_preserves_decay(self) -> None:
        up = np.full((3, 2), 0.8, "f")
        down = np.zeros_like(up)
        original = np.array([[0.0, 0.25], [0.75, 1.0], [1.0, 0.0]], "f")
        terms = (up, down, 0.5 * up, 0.05 * up, 30 * up)
        new = render.temper(terms, original, 1.0)
        np.testing.assert_allclose(new[0], [[0.8, 0.6], [0.2, 0], [0, 0.8]])
        np.testing.assert_equal(up, np.full((3, 2), 0.8, "f"))
        for a, b in zip(terms[1:], new[1:], strict=True):
            self.assertIs(a, b)
        np.testing.assert_equal(render.temper(terms, original, 0.0)[0], up)
        np.testing.assert_allclose(
            render.temper(terms, original, 0.5)[0], (new[0] + up) / 2
        )
        for bad in (
            original[::-1, :1],
            original + 1.1,
            original - 0.1,
            np.full_like(original, np.nan),
        ):
            with self.assertRaises(ValueError):
                render.temper(terms, bad, 0.5)
        for bad in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                render.Recipe(inhibit_supported=bad).validate()

    def test_inhibition_uses_actual_original_weather(self) -> None:
        x = np.zeros((128, 128, 14), "f")
        x[:, 64:, 0] = 0.55
        x[:, 64:, 1] = 0.10
        before = x.copy()
        prior = render.gen.smooth_prior_from_env(*np.moveaxis(x[..., :3], -1, 0))
        _, support = render.replay.channel(x, 39, prior)
        a = np.ones((128, 128), "f")
        damped = render.temper((a, np.zeros_like(a)), support[0], 1.0)
        self.assertTrue((damped[0][:, :48] == 1).all())
        self.assertFalse(damped[0][:, 80:].any())
        np.testing.assert_equal(x, before)

    def test_conservative_guards(self) -> None:
        base = np.array([[-32, 35, 44, 59, 21, 33, 34.9, 27]], "f")
        drawn = np.array([[53, -32, 21, 52, 12, 60, 38, 12]], "f")
        v = np.ones_like(base, bool)
        v[0, -1] = False
        on = np.ones_like(base)
        off = np.zeros_like(base)
        for h in (13, 14, 15):
            np.testing.assert_array_equal(
                render.protect(base, drawn, v, on, off, h), base
            )
        np.testing.assert_array_equal(
            render.protect(base, drawn, v, off, off, 50), base
        )
        c = render.protect(base, drawn, v, on, off, 50)
        self.assertFalse((c[base < 35] >= 35).any())
        np.testing.assert_array_equal(c[base >= 35], base[base >= 35])
        self.assertEqual(c[0, -1], 27)
        self.assertEqual(c[0, 4], 12)
        self.assertGreater(c[0, 0], 20)

    def test_linear_reflectivity_and_bounded_withdrawal(self) -> None:
        ref = np.array([[-32.0, 20.0, 28.0, 19.0, 35.0, 34.0, 8.0, -32.0]], "f")
        drawn = np.array([[30.0, -32.0, -32.0, 29.0, -32.0, 65.0, 8.0, 30.0]], "f")
        active = np.array([[1, 0, 1, 0, 0, 1, 1, 1]], "f")
        mask = np.ones_like(ref, bool)
        mask[0, -1] = False
        blended = render.protect(ref, drawn, mask, active, 1 - active, 48, active * 0.2)
        self.assertAlmostEqual(float(blended[0, 0]), 10 * np.log10(200.0), places=5)
        self.assertAlmostEqual(float(blended[0, 1]), 10 * np.log10(57.0), places=5)
        np.testing.assert_array_equal(
            blended[0, [2, 3, 4, 5, 6, 7]], ref[0, [2, 3, 4, 5, 6, 7]]
        )
        for bad in (active * 1.5, active - 1, np.zeros((4, 4))):
            with self.assertRaises(ValueError):
                render.protect(ref, drawn, mask, active, 1 - active, 44, bad)

    def test_low_marginal_wet_risk_does_not_force_decay_when_keep_is_high(self) -> None:
        p = np.zeros((128, 128, len(network.NAMES)), "f")
        p[..., 3] = 26
        p[:64, :64, 14] = 0.78
        p[:64, 64:, 17] = 0.71
        p[64:, 64:, 0] = 0.5
        a = render.forcing(p, np.ones((128, 128), bool), 38, render.Recipe(power=1.0))
        self.assertFalse(a[0].any())
        self.assertFalse(a[1][:64].any())
        self.assertFalse(a[1][:, 64:].any())
        self.assertTrue((a[1][64:, :64] > 0).all())
        for recipe in (render.Recipe(power=-1.0), render.Recipe(weak_weight=1.0)):
            with self.assertRaises(ValueError):
                recipe.validate()

    def test_weather_forcing_only_changes_inside_confident_region(self) -> None:
        p = np.zeros((128, 128, len(network.NAMES)), "f")
        p[30:60, 30:60, :4] = [0.4, 0.22, 0.015, 27]
        mask = p[..., 3] > 0
        cfg = render.Recipe(power=1.0, rise=0.11, span=0.10, weak_weight=0.1)
        u, d, _, _, dbz = render.forcing(p, mask, 48, cfg)
        self.assertTrue(np.allclose(u[mask], cfg.lift))
        self.assertFalse(u[~mask].any())
        self.assertFalse(d.any())
        self.assertTrue((dbz[mask] > 19).all())

    def test_protect_full_frames_including_unobserved_pixels(self) -> None:
        rng = np.random.default_rng(9)
        base = rng.uniform(5, 55, (2, 3, 128, 128)).astype("f")
        mask = np.ones((2, 128, 128), bool)
        mask[:, 1, 2] = False
        h = np.array([13, 51])
        product.protect(base, base, mask, h)
        for idx in ((0, 2, 27, 48), (1, 1, 1, 2)):
            b = base.copy()
            b[idx] = -32.0
            with self.assertRaises(ValueError):
                product.protect(b, base, mask, h)

    def test_identity_settings_skip_sampler(self) -> None:
        base = np.full((1, 3, 128, 128), -32.0, "f")
        p = np.ones((1, 3, 64, 64, len(network.NAMES)), "f2")
        p[..., 3] = 26.0
        result, c = render.sample(
            None,
            render.Recipe(lift=0, fade=0),
            p,
            np.array([[109, 330]]),
            482202,
            np.array([32]),
            None,
            None,
            np.ones((1, 128, 128), bool),
            base,
        )
        np.testing.assert_array_equal(result, base)
        self.assertFalse(c.any())

    def test_fixed_and_advected_development_changes_activation(self) -> None:
        m = np.zeros((24, 24, len(network.NAMES)), "f")
        m[..., :4] = [0.32, 0.21, 0.03, 26.0]
        m[:12, :, 4] = 0.09
        m[12:, :, 11] = 0.09
        mask = np.ones(m.shape[:2], bool)
        wet = render.forcing(m, mask, 43, render.Recipe())[0]
        fixed = render.forcing(m, mask, 43, render.Recipe(trend=0))[0]
        self.assertGreater(wet[0, 0], wet[-1, 0])
        self.assertEqual(fixed[0, 0], fixed[-1, 0])


class RadarComparison(unittest.TestCase):
    @staticmethod
    def trial(h: int, t: int, missing: bool = False) -> tuple:
        truth = np.full((3, 128, 128), -32.0, "f")
        truth[:, :4] = np.nan
        for i in range(3):
            truth[i, 35:54, 31 + 6 * i : 47 + 6 * i] = 25.0
            truth[i, 36:45, 34 + 6 * i : 40 + 6 * i] = 46.0
        base = np.nan_to_num(truth, nan=-32.0)
        new = base.copy()
        if h > 15:
            base[:, 48:54, 31:59] = -32.0
        if missing:
            truth[1] = np.nan
        return evaluation.compare(
            truth,
            np.stack((base, new), axis=1),
            h,
            t,
            "DDC",
            np.array([55, 41]),
            np.ones((128, 128), bool),
            base < 5,
        )

    def test_matched_maps_paired_blocks_and_zero_support(self) -> None:
        series = [
            self.trial(h, t) for h in (13, 26, 35, 45, 58) for t in (482202, 482450)
        ]
        data = evaluation.aggregate(
            [r for f, _ in series for r in f], [r for _, p in series for r in p]
        )
        report = evaluation.decision(data, False, 80)
        self.assertEqual(report["late"]["weeks"], 2)
        self.assertEqual(report["late"]["frames"], 16)
        self.assertEqual(report["earlier"]["frames"], 14)
        self.assertAlmostEqual(
            report["late"]["thresholds"]["20"]["fss33"]["candidate"], 1.0
        )
        self.assertAlmostEqual(
            report["late"]["thresholds"]["20"]["false_per_1000"]["change"], 0.0
        )
        counts = report["late"]["weather_support"]["zero"]
        self.assertEqual(counts["extra_hits"], counts["wet"])
        self.assertGreater(counts["extra_hits"], 0)
        self.assertEqual(report["per_lead"]["14"]["fss33"], [1.0, 1.0])
        self.assertNotEqual(report["summary"]["decision"], "national trial only")
        with self.assertRaises(ValueError):
            evaluation.decision(data, True, 80)

    def test_missing_frame_skips_adjacent_pairs(self) -> None:
        frames, steps = self.trial(44, 482202, True)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["span"], 2)
        self.assertEqual(steps[0]["start"], 482202)
        self.assertEqual(steps[0]["base"], 46)

    def test_correct_direction_of_attribution(self) -> None:
        arms = score.selected(["alone", "opposite", "physics"])
        self.assertEqual(arms["physics"], (0, 3))
        self.assertEqual(arms["versus_opposite"], (2, 3))
        self.assertEqual(arms["versus_alone"], (1, 3))

    def test_native_brier_fractions(self) -> None:
        raw = np.full((3, 128, 128), np.nan, "f")
        raw[:, 10:110, 12:112] = -32.0
        raw[:, 20:100, 40:80] = 25.0
        y = targets.make(raw, np.zeros((3, 64, 64, 2), "f"), (10, 22))[1]
        p = np.full((3, 64, 64, len(network.NAMES)), 0.5, "f")
        p[1, :, :, 1] = 0.32
        val, hist = evaluation.probabilistic(y, p)
        self.assertEqual(val.shape, (3, len(evaluation.PRED), 4))
        self.assertAlmostEqual(val[0, 1, 3] / val[0, 1, 0], 0.25)
        self.assertAlmostEqual(val[1, 1, 3] / val[1, 1, 0], 0.32 * 0.68, places=6)
        self.assertEqual(val[0, 1, 1] * 4, 3200)
        self.assertEqual(hist[0].sum(axis=0)[1] * 4, 3200)
        vals = {
            "lead": np.array([22, 44]),
            "issue": np.array([482582, 482902]),
            "probability": np.stack([val, val]),
            "histogram": np.stack([hist, hist]),
        }
        r = evaluation.risk_report(vals, 50)
        self.assertLess(r["late"]["p20"]["physics_minus_alone"]["change"], 0)

    def test_stricter_calendar_preserves_all_rows_within_triplet(self) -> None:
        a, b = self.trial(16, 482202)
        c, d = self.trial(26, 482202)
        data = evaluation.aggregate(a + c, b + d)
        kept = score.restricted(data, [["DDC", 482202, 26]])
        self.assertEqual(kept["base"].tolist(), [26, 27, 28])
        self.assertEqual(kept["pair_base"].tolist(), [27, 28, 28])
        self.assertEqual(len(kept["scores"]), 3)
        self.assertEqual(len(kept["pair_common"]), 3)

    def test_legacy_clock_includes_both_sides_of_partial_hours(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "20260101_DDC.npz"
            # No radar outcomes are present in this test file.
            np.savez(f, site="DDC", times=np.array([[7 * 3600], [9 * 3600 + 2400]]))
            related, exact = legacy.calendar(Path(d))
            self.assertEqual(sorted(related), [7, 9, 10])
            self.assertEqual(exact, {7: {"DDC"}})
            info = {
                "cases": [
                    {"lead": 7, "issue": 0, "sites": ["DDC"]},
                    {"lead": 22, "issue": 0, "sites": ["DDC"]},
                ]
            }
            result = legacy.subset(related, exact, info)
            self.assertEqual(result["direct"], 1)
            self.assertEqual(result["retained"], [["DDC", 0, 22]])


class RecountTest(unittest.TestCase):
    def test_all_windows_including_missing_edges(self) -> None:
        r = np.random.default_rng(23)
        mask = r.random((15, 31)) < 0.48
        counts = recount.windows(mask)
        for i, j in np.ndindex(mask.shape):
            self.assertEqual(
                counts[i, j], mask[max(0, i - 5) : i + 6, max(0, j - 5) : j + 6].sum()
            )
        with self.assertRaises(ValueError):
            recount.windows(mask.astype(float))

    def test_masked_footprint_and_onset_recount_against_paired_scorer(self) -> None:
        rng = np.random.default_rng(93)
        maps = rng.choice(np.array([-32, 12, 20, 33], "f"), (3, 2, 128, 128))
        obs = rng.choice(np.array([-32, 5, 19, 20, 39], "f"), (3, 128, 128))
        obs[rng.random(obs.shape) < 0.04] = np.nan
        obs[:, 5:14, 9:80] = np.nan
        mask = np.ones((128, 128), bool)
        scans, pairs = evaluation.compare(
            obs, maps, 41, 123, "XX", np.array([2, 5]), mask, ~mask
        )
        earlier, action = evaluation.compare(
            obs, maps, 18, 400, "XX", np.array([2, 5]), mask, ~mask
        )
        data = evaluation.aggregate(earlier + scans, action + pairs)
        card = evaluation.decision(data, False, 20, False)["late"]
        counts = sum(recount.frame(y, x) for y, x in zip(obs, maps, strict=True))
        steps = np.stack(
            [
                recount.transition(obs, maps, 0, 1)
                + recount.transition(obs, maps, 1, 2),
                recount.transition(obs, maps, 0, 2),
            ]
        )
        result = recount.verification(card, counts, steps)
        self.assertEqual(result["cells"], int(np.isfinite(obs).sum()))
        self.assertEqual(result["observed"], int((obs >= 20).sum()))
        np.testing.assert_equal(
            recount.frame(obs[0] * np.nan, maps[0]), np.zeros((2, 6))
        )
        steps[0, 0, 1] += 1
        with self.assertRaises(ValueError):
            recount.verification(card, counts, steps)
        counts[1, 3] += 1
        with self.assertRaises(ValueError):
            recount.verification(card, counts, steps)

    def test_omitted_launch_is_for_influence_only(self) -> None:
        one = np.array([[9, 3, 8, 2, 2, 4], [9, 3, 6, 2, 3, 4]])
        two = np.array([[9, 3, 7, 3, 1, 2], [9, 3, 7, 2, 0, 2]])
        out = recount.changes({"a": one, "b": two})
        self.assertEqual(out["a"]["delta"], 0.25)
        self.assertEqual(out["a"]["without"], -0.5)
        self.assertEqual(out["b"]["extra_hits"], -1)
        self.assertEqual(out["a"]["extra_false"], -2)
        self.assertIsNone(recount.changes({"x": one})["x"]["without"])


class DiagnosticTest(unittest.TestCase):
    def test_ordered_probabilities_and_ties(self) -> None:
        perfect = np.array([[10, 0, 1], [20, 20, 20]])
        self.assertEqual(diagnose.ranking(perfect)["auc"], 1.0)
        self.assertEqual(diagnose.ranking(perfect[::-1])["auc"], 0.0)
        self.assertEqual(diagnose.ranking(perfect.sum(0, keepdims=True))["auc"], 0.5)
        self.assertIsNone(diagnose.ranking(perfect[:1])["auc"])

    def test_missing_and_previous_support(self) -> None:
        y = np.array([[20, 22, 0, 0, np.nan], [0, np.nan, 20, 20, 0]], "f")
        base = np.array([[22, 21, 0, 5, 27], [0, 20, 5, 25, 0]], "f")
        mask = np.array([[False] * 5, [False, False, False, False, True]])
        regions = diagnose.segments(y, base, mask, 1)
        stats = diagnose.counts()
        diagnose.add(stats, 1, regions, y[1] >= 20, {"p20": np.full(5, 0.2)})
        sums = stats["p20"][1].sum(1)
        np.testing.assert_equal(sums[:4, 0], np.ones(4))
        np.testing.assert_equal(sums[:4, 1], [0, 0, 1, 1])
        np.testing.assert_equal(sums[4:, 0], [1, 0, 1, 1])
        self.assertNotIn("common", diagnose.segments(y, base, mask, 0))
        with self.assertRaises(ValueError):
            diagnose.add(stats, 1, regions, y[1] >= 20, {"p20": np.ones(5) * -1})


class LocalPlacementTest(unittest.TestCase):
    def test_ranking_is_conditioned_on_the_same_scan(self) -> None:
        area = np.ones((2, 3))
        y = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        q = np.stack((y, 1 - y, np.full_like(y, 0.4)))
        stats = spatial.compare(area, y, q)
        np.testing.assert_array_equal(stats[:, 4] / stats[:, 5], [1, 0, 0.5])
        err = ((q - y) ** 2).mean((1, 2))
        uniform = ((q.mean(axis=(1, 2), keepdims=True) - y) ** 2).mean((1, 2))
        np.testing.assert_allclose(
            (2 * stats[:, 3] - stats[:, 2]) / 6, uniform - err, atol=1e-12
        )
        # Perfect identification of wet days alone produces no local pairs.
        for value in (0.0, 1.0):
            a = np.full_like(y, value)
            stats = spatial.compare(area, a, a[None])
            self.assertFalse(stats[:, 2:].any())

    def test_partial_overlap_and_missing_observations(self) -> None:
        a = np.array([[0, 0.5, 0.25, 1.0]])
        wet = np.array([[0, 0.25, 0.25, 0.0]])
        p = np.array([[[0.7, 0.1, 0.6, 0.05]]])
        stats = spatial.compare(a, wet, p)
        pairs = agree = 0
        for i in range(4):
            for j in range(4):
                w = wet[0, i] * (a[0, j] - wet[0, j])
                pairs += w
                agree += w * (0.5 if i == j else float(p[0, 0, i] > p[0, 0, j]))
        np.testing.assert_allclose(stats[0, 4:], [agree, pairs])
        self.assertFalse(spatial.compare(a * 0, wet * 0, p).any())
        for wrong in (wet + 1, wet - 1, wet * np.nan):
            with self.assertRaises(ValueError):
                spatial.compare(a, wrong, p)

    def test_footprints_partition_measured_area(self) -> None:
        y = np.full((128, 128), np.nan)
        y[10:44, 40:71] = 21
        y[40:42, 48:58] = -32
        base = np.tile(np.repeat([-32.0, -32.0, 9.0, 21.0], 32), (128, 1))
        dry = np.zeros_like(base, dtype=bool)
        dry[:, :32] = True
        for center in ((0, 1), (1, 0)):
            a = spatial.breakdown(y, base, dry, center)
            np.testing.assert_array_equal(a[0], a[1:].sum(0))
            self.assertEqual(a[0, 0].sum() * 4, np.isfinite(y).sum())
            self.assertEqual(a[0, 1].sum() * 4, (y >= 20).sum())
        with self.assertRaises(ValueError):
            spatial.breakdown(y, base, ~dry, (0, 1))


class ExamplesForReview(unittest.TestCase):
    def test_measured_scenes_reconcile_hits_and_false_echoes(self) -> None:
        counts = {"observed_echo": [124, 124], "hit": [31, 33], "false": [73, 75]}
        a = {
            "frames": 3,
            "thresholds": {"20": {"counts": counts}},
            "systems": {
                "organized": {
                    "frames": 1,
                    "counts": [[500, 121, 100, 30], [500, 121, 105, 32]],
                },
                "small": {"frames": 1, "counts": [[500, 3, 1, 1], [500, 3, 2, 1]]},
                "dry": {"frames": 1, "counts": [[500, 0, 3, 0], [500, 0, 1, 0]]},
            },
        }
        rows = review.scenes(a)
        self.assertEqual([r["hits"] for r in rows], [2, 0, 0])
        self.assertEqual([r["false"] for r in rows], [3, 1, -2])
        for pair in counts.values():
            pair[1] += 1
            with self.assertRaises(ValueError):
                review.scenes(a)
            pair[1] -= 1
        a["systems"]["dry"]["counts"][1][0] -= 1
        with self.assertRaises(ValueError):
            review.scenes(a)

    def test_clock_ties_median_and_quiet_risk(self) -> None:
        rows = [
            {
                "issue": 100 + i,
                "site": "XX",
                "lead": 36,
                "observed": 140,
                "delta": d,
                "false_change": 0,
            }
            for i, d in enumerate([0.25, 0.35, -0.15, 0.25, 0.75])
        ]
        rows.extend(
            [
                {
                    "issue": 60,
                    "site": "XY",
                    "lead": 36,
                    "observed": 0,
                    "delta": None,
                    "false_change": 7,
                },
                {
                    "issue": 63,
                    "site": "BD",
                    "lead": 36,
                    "observed": 0,
                    "delta": None,
                    "false_change": 3,
                },
            ]
        )
        a = evidence.rank(rows)
        self.assertEqual(a, evidence.rank(rows[::-1]))
        self.assertEqual([q["issue"] for title, q in a], [103, 104, 102, 60])
        with self.assertRaises(ValueError):
            evidence.rank(rows[:2])

    def test_require_three_measured_late_scans(self) -> None:
        y = np.zeros((3, 128, 128), "f")
        x = np.zeros((3, 2, 128, 128), "f")
        y[:, 50:70, 50:70] = 22
        x[:, 1] = y
        self.assertIsNone(evidence.window(123, "XX", 35, y, x))
        r = evidence.window(123, "XX", 36, y, x)
        self.assertEqual(r["delta"], 1.0)
        self.assertEqual(r["observed"], 1200)
        self.assertEqual(r["counts"][1][1][-1], 400)
        y[2, 20:, :] = np.nan
        self.assertIsNone(evidence.window(123, "XX", 36, y, x))
