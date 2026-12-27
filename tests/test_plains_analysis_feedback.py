"""Guard feedback physics, the selected forecast, and independent radar scoring."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.fart_analysis import (
    confirm,
    fast_roll,
    feedback,
    growth,
    locked,
    national_cost,
    radar_archive,
    withdraw,
)
from scripts.fart_analysis.calendar import issues
from scripts.fart_lifetime import scoring

DOC = Path(__file__).resolve().parents[1] / "docs"


class State(unittest.TestCase):
    def test_compact_grids_preserve_all_weather_arrays(self) -> None:
        rng = np.random.default_rng(331)
        a = rng.normal(size=(4, 90, 46)).astype("f")
        a[:, :, 0] = rng.uniform(710, 1020, (4, 90))
        a[:, :, 5] = rng.uniform(0, 2300, (4, 90))
        a[:, :, 10::5] += np.arange(1, 9) * 700
        b = a[:, :, [0, 5, *range(6, 36)]]
        for h in range(10):
            g, u, _ = national_cost.background(a, h)
            ref = feedback.Weather.raw(g, u[:, :6])
            x = fast_roll.unpack(b, h)
            for v in vars(ref):
                np.testing.assert_array_equal(getattr(ref, v), getattr(x, v))

    def test_condensation_warms_and_preserves_vapor_plus_liquid(self) -> None:
        t = np.zeros((3, 6), "f")
        q = np.array([0.001, 0.015, 0.03], "f")[:, None] + t
        heat, after, liquid = feedback.limit_temperature(t, q)
        self.assertTrue((heat >= t).all())
        self.assertTrue((after >= 0).all())
        self.assertTrue((liquid >= 0).all())
        self.assertTrue((heat[2] > heat[0]).all())
        np.testing.assert_allclose(after + liquid, q, atol=1e-7)

    def test_boundaries_and_dry_fade(self) -> None:
        x = np.full((128, 128), 22, "f")
        x[0, :] = 37
        x[:, 0] = -32
        off = np.zeros_like(x)
        valid = np.ones_like(x, dtype=bool)
        valid[:, 0] = False
        for h in (13, 15, 21, 36, 60):
            e = growth.Evidence(x, x * 0, valid, h, off, off, off, off, off, off, off)
            for rule in withdraw.candidates().values():
                y = rule.apply(e)
                self.assertTrue((y[:, 0] == -32).all())
                np.testing.assert_array_equal(x[0], y[0])
                if h <= 15:
                    np.testing.assert_array_equal(x, y)
            if h >= 36:
                self.assertLess(locked.RULE.apply(e)[1, 1], 20)


class Registration(unittest.TestCase):
    def test_ends_and_issued_code_match(self) -> None:
        info = json.loads((DOC / "fart-analysis-lock-20261227.json").read_bytes())
        self.assertEqual(locked.signature(), info["protocol"]["code"])
        jobs = radar_archive.read(DOC / "fart-analysis-radar-20261227.json")
        owners = {}
        for job, owner in zip(
            jobs, confirm.clusters(np.asarray([j["issue"] for j in jobs])), strict=True
        ):
            for v in range(job["start"], job["start"] + 3):
                self.assertEqual(owners.setdefault(v, owner), owner)
        self.assertEqual(len(set(owners.values())), 43)
        self.assertEqual(len(issues(2026)), 288)
        with self.assertRaises(ValueError):
            confirm.clusters(issues(2025))

    def test_observations_block_issue_even_if_empty(self) -> None:
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            locked.sealed(root)
            (root / "observed").mkdir()
            with self.assertRaises(ValueError):
                locked.sealed(root)
            (root / "observed").rmdir()
            (root / "responses.json").touch()
            with self.assertRaises(ValueError):
                locked.sealed(root)
            with self.assertRaises(ValueError):
                confirm.inventory(root, "bad")

    def test_direct_counts_exclude_coverage_gaps(self) -> None:
        y = np.full((128, 128), -32, "f")
        y[0, :] = np.nan
        y[1, :] = 20
        maps = np.full((2, 128, 128), -32, "f")
        maps[:, 0:2, :] = 21
        maps[1, 2, :] = 22
        row = {
            "lead": 40,
            "offset": 1,
            "name": "APX",
            "valid": 50,
            "primary": True,
            "maps": maps,
            "support": np.ones(y.shape, bool),
        }
        a = confirm.counts(y, maps)
        np.testing.assert_array_equal(a[:, 2], [128, 256])
        np.testing.assert_array_equal(a, scoring.single(row, y)["scores"][:, 1, :4])
        maps[1, 5, :] = 40
        with self.assertRaises(ValueError):
            scoring.single(row, y)
