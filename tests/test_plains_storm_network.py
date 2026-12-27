"""Regress clocks, geography, conserved fields and the private r29a control."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.fart_analysis import moist
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import (
    archive,
    cases,
    physics,
    radar,
    reference,
    reserve,
    weather,
)


class CalendarTest(unittest.TestCase):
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
