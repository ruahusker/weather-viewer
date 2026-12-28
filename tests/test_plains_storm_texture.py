"""Paired texture and independent transition archive guardrails."""

import unittest
from datetime import UTC, datetime

import numpy as np

from scripts.fart_unified import antithetic as anti
from scripts.fart_unified import texture_score as tex
from scripts.fart_unified import transition_archive as transitions


class TextureTest(unittest.TestCase):
    def test_common_mask(self) -> None:
        a = np.zeros((24, 24), "f")
        b = a.copy()
        mask = np.ones(a.shape, bool)
        a[:12] = 20
        b[:, :12] = 20
        y = a.copy()
        y[0] = np.nan
        mask[1] = False
        v = tex.record(a, b, y, mask)
        np.testing.assert_array_equal(v[:8], [144, 120, 144, 120, 0, 120, 0, 120])
        self.assertAlmostEqual(v[8], v[9])
        self.assertGreater(v[13], v[12])

    def test_identical(self) -> None:
        a = np.zeros((32, 32), "f")
        a[5:20] = 28
        v = tex.record(a, a, a, np.ones_like(a, bool))
        d = tex.summary(np.arange(3) * 168, np.stack([v] * 3))
        self.assertEqual(d["fraction_of_original_still_wet"], [1.0, 1.0, 1.0])
        self.assertEqual(d["agreement33"], [1.0, 1.0, 1.0])
        self.assertIsNone(d["groups"]["reverse_only"]["confirmation"][0])

    def test_coverage(self) -> None:
        a = np.ones((1, 20, 20), "f") * 24
        ok = np.zeros_like(a, bool)
        ok[:, :, :7] = True
        x = anti.density(a, ok)
        np.testing.assert_allclose(x[ok], 1, atol=1e-5)
        self.assertFalse(x[~ok].any())
        with self.assertRaises(ValueError):
            tex.record(a[0], a[0], a[0], ok[0] & False)

    def test_reversed_evidence_never_draws_own_echo(self) -> None:
        old = np.zeros((2, 21, 21), "f")
        new = old.copy()
        old[0, 5, 8] = new[0, 5, 8] = 38
        new[1, 10, 8] = 26
        reverse = old.copy()
        reverse[:, 11:, 11:] = 32
        for y in anti.blend(
            old, new, reverse, reverse, np.ones_like(old, bool)
        ).values():
            self.assertTrue(np.all(y >= old))
            self.assertTrue(np.all(y <= new))
            self.assertEqual(y[0, 5, 8], 38)
            self.assertFalse(y[:, 11:, 11:].any())


def stamp(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=UTC).timestamp() // 3600)


class RadarCalendar(unittest.TestCase):
    def test_unique_by_valid_time(self) -> None:
        t = stamp(2021)
        m = transitions.calendar(
            {t: [("DMX", 2), ("DMX", 40)], t + 24: [("DMX", 16), ("OAX", 4)]}
        )
        d = transitions.description(m)
        self.assertEqual(d["triples"], 3)
        self.assertEqual(len(d["scans"]), 4)
        self.assertEqual(d["per_year"], {"2021": 4})
        self.assertIn(("OAX", t + 26), d["scans"])

    def test_chronology(self) -> None:
        t = stamp(2024, 12, 31)
        self.assertEqual(
            transitions.calendar({t: [("DMX", 24), ("OAX", 23)]}), {t: [("OAX", 21)]}
        )
        for u in [stamp(2019), stamp(2025), stamp(2026)]:
            with self.assertRaises(ValueError):
                transitions.calendar({u: [("DMX", 40)]})
        with self.assertRaises(ValueError):
            transitions.calendar({t: [("DMX", 6), ("DMX", 6)]})
