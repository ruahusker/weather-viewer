"""Raw gate sensitivity and independent ASOS verification checks."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import polar_fields as fields
from scripts.fart_unified import polar_targets as targets
from scripts.fart_unified import surface_witness as ground


class EchoQualityTests(unittest.TestCase):
    def test_tightening_screen_cannot_create_echo(self) -> None:
        y = np.full((128, 128), np.nan, "f")
        y[:2, :5] = 25
        y[3, 4] = 19
        events = np.repeat((y >= 20)[None], 5, 0)
        events[1:4, 0, 0] = False
        events[2:4, 0, 1] = False
        events[4, 1, 3] = False
        encoded = fields.pack(events.reshape(5, -1))
        self.assertEqual(encoded.shape, (4, 2))
        np.testing.assert_array_equal(fields.masks(y, encoded), events)
        events[3, 0, 0] = True
        with self.assertRaises(ValueError):
            fields.pack(events.reshape(5, -1))
        encoded[1, -1] |= 1
        with self.assertRaises(ValueError):
            fields.masks(y, encoded)

    def test_unchanged_missing_and_clear(self) -> None:
        y = np.full((128, 128), np.nan, "f")
        y[0] = 4.99
        self.assertFalse(fields.masks(y, np.zeros((4, 0), "u1")).any())
        with patch.object(targets.storm_archive, "column", side_effect=AssertionError):
            scan, distribution = targets.decode("DIX", 450000, y)
        self.assertEqual(scan, "clear")
        self.assertEqual(distribution.sum(), 128)
        self.assertEqual(distribution[..., 0].sum(), 128)

    def test_year_firewall(self) -> None:
        for g in ("train", "reserve", "audit"):
            with self.assertRaises(ValueError):
                fields.folder(Path("x"), g)
            with self.assertRaises(ValueError):
                ground.Ground(g)
        for year in (2019, 2025, 2026):
            with self.assertRaises(ValueError):
                targets.home(Path("x"), year)
            with self.assertRaises(ValueError):
                targets.plan(year)
        with self.assertRaises(ValueError):
            targets.decode("DIX", 493922, np.zeros((128, 128), "f"))
        self.assertEqual(sum(x[0] for x in targets.COUNTS.values()), 26977)
        self.assertEqual(sum(x[1] for x in targets.COUNTS.values()), 9795)

    def test_aggregate_support(self) -> None:
        y = np.full((128, 128), np.nan, "f")
        y[0, :4] = [8, 19, 20, 44]
        out = targets.counts(y)
        y[0, :4] = [4, 10, 19, 44]
        cleaned = targets.counts(y)
        targets.compare(out, cleaned)
        with self.assertRaises(ValueError):
            targets.compare(cleaned, out)
        cleaned[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            targets.compare(out, cleaned)

    def test_both_station_hours_and_monthly_eligibility(self) -> None:
        x = np.zeros((2, 5, len(ground.observations.SURFACE)), "f2")
        allowed = np.ones(x.shape[:2], bool)
        allowed[0, 0] = False
        x[1, 1, 8] = np.nan
        x[0, 2, 12] = np.nan
        x[1, 3, 12] = 1
        x[1, 4, 8] = 0.01
        x[1, 4, 12] = 1
        x[0, 4, 9] = np.nan
        valid, obs = ground.reported(x, allowed)
        np.testing.assert_array_equal(valid, [False, False, False, True, True])
        self.assertTrue(obs[3, 1])
        self.assertFalse(obs[3, 2])
        self.assertTrue(obs[4, 2])
        self.assertFalse(obs[4, 4])
        with self.assertRaises(ValueError):
            ground.reported(x[:1], allowed)

    def test_same_location_for_radar_credit(self) -> None:
        x = np.zeros((5, 5), "f")
        m = x.copy()
        y = x.copy()
        y[3, 1] = 22
        m[3, 2] = 21
        unsupported = np.ones_like(y, dtype=bool)
        f = ground.flags(x, m, y, unsupported)
        self.assertTrue(f[5])
        self.assertFalse(f[7])
        m[3, 1] = 20
        self.assertTrue(ground.flags(x, m, y, unsupported)[8])
        unsupported[3, 2] = False
        self.assertFalse(ground.flags(x, m, y, unsupported)[8])
        x[0, 0] = 20
        self.assertFalse(ground.flags(x, m, y, unsupported)[2])
        y[0, 1] = np.nan
        with self.assertRaises(ValueError):
            ground.flags(x, m, y, unsupported)

    def test_station_overlap_uses_distance_then_site(self) -> None:
        self.assertLess(
            ground.proximity(65, 64, "DIX"), ground.proximity(62, 64, "ABR")
        )
        self.assertLess(
            ground.proximity(64, 65, "ABR"), ground.proximity(63, 64, "DIX")
        )
