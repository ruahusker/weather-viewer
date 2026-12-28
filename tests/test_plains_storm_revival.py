"""Guard late-hour changes using simulated history alone and audit net totals."""

import unittest

import numpy as np

from scripts.fart_unified import choices, revival
from scripts.fart_unified import reentry_audit as audit


class ReentryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.h = np.array([15, 34, 35, 36, 48, 60])
        shape = (len(self.h), 128, 128)
        self.b = np.full(shape, 10, "f")
        self.b[:, 20:30] = 40
        self.b[:, 16:18] = 21
        self.b[:, 33:37] = 0
        self.mask = np.ones(shape, bool)
        self.mask[:, :10] = False
        self.m = self.b.copy()
        self.m[(self.b < 20) & self.mask & (self.h[:, None, None] > 15)] = 26
        self.m[:, 80:82] = self.b[:, 80:82]
        self.prev = np.zeros((len(self.h), 2, 128, 128), "u1")
        self.prev[:, 0] = 90
        self.prev[:, 1, :, 10:15] = 20
        self.prev[:, 0, :, 25:30] = 79
        self.prev[:, :, :10] = 255
        self.row = choices.Pair(
            41,
            np.repeat(["KAAA"], len(self.h)),
            self.h,
            self.b,
            self.m,
            self.mask,
            np.empty(0),
        )
        self.w = (
            np.array([3, 4, 5]),
            np.zeros((3, 32, 32, 2), "f"),
            np.ones((3, 32, 32), bool),
        )

    def test_protected_areas_and_quarter_dbz_boundaries(self) -> None:
        fields, stats = revival.apply(self.row, self.prev, self.w)
        x = fields["half"]
        np.testing.assert_array_equal(x[:3], self.m[:3])
        for z in fields.values():
            np.testing.assert_array_equal(z >= 5, self.m >= 5)
            same = (
                (self.b >= 20)
                | ~self.mask
                | (self.prev[:, 1] > 0)
                | (self.prev[:, 0] < 80)
            )
            np.testing.assert_array_equal(z[same], self.m[same])
            self.row.validate(z)
            self.assertTrue((x <= z).all())
            self.assertTrue((z <= self.m).all())
        self.assertEqual(x[-1, 64, 64], 18)
        self.assertEqual(x[-1, 33, 64], 15.5)
        self.assertTrue(stats[0, 0] > 0)
        np.testing.assert_array_equal(fields["wind"], fields["reverse"])
        np.testing.assert_array_equal(fields["static"], fields["wind"])

    def test_invalid_history_never_counts_as_gap(self) -> None:
        self.prev[5, 1, 50, 60] = 255
        with self.assertRaises(ValueError):
            revival.apply(self.row, self.prev, self.w)

    def test_unavailable_wind_preserves_half_policy(self) -> None:
        self.w[2][:] = False
        fields, summary = revival.apply(self.row, self.prev, self.w)
        self.assertFalse(summary[:, 1].any())
        for z in fields.values():
            np.testing.assert_array_equal(z, fields["half"])

    def test_pressure_increment_uses_previous_rain_upstream(self) -> None:
        old = np.zeros((2, 128, 128), "u1")
        old[1, 58:71, 43:55] = 100
        v = np.zeros((32, 32, 2), "f")
        v[..., 0] = 15
        valid, signals = revival.release(
            old, np.ones_like(old[0], bool), v, self.w[2][0]
        )
        self.assertTrue(valid[64, 64])
        self.assertAlmostEqual(float(signals["wind"][64, 64]), 2 / 3, places=5)
        self.assertEqual(float(signals["reverse"][64, 64]), 0)
        self.assertEqual(float(signals["static"][64, 64]), 0)

    def test_change_is_continuous_and_no_overshoot(self) -> None:
        a = np.linspace(0, 19.99, 20, dtype="f")
        b = np.full(20, 24, "f")
        np.testing.assert_allclose(revival.adjust(a, b, np.ones_like(a)), b)
        np.testing.assert_allclose(
            revival.adjust(a, b, np.zeros_like(a)), (b + np.maximum(5, a)) / 2
        )
        with self.assertRaises(ValueError):
            revival.adjust(a, b, np.full_like(a, 1.02))

    def test_score_buckets_keep_unknown_middle_and_paired_endpoints(self) -> None:
        y = np.array(
            [
                [20, 21, 22, 25, 23, 22],
                [np.nan, 20, 19, 5, 5, 8],
                [20, 11, 12, 24, 16, np.nan],
            ],
            "f",
        )[:, :, None]
        b = np.array(
            [
                [20, 20, 18, 21, 21, 22],
                [0, 5, 15, 20, 25, 18],
                [18, 20, 19, 20, 15, 12],
            ],
            "f",
        )[:, :, None]
        c = np.array(
            [
                [20, 20, 20, 18, 20, 22],
                [6, 18, 20, 19, 15, 3],
                [24, 17, 21, 17, 24, 21],
            ],
            "f",
        )[:, :, None]
        t = audit.table(y, b, c)
        self.assertEqual(int(t.sum()), 5)
        self.assertEqual(t[0, 1, 0, 1, 0, 0, 1], 1)
        self.assertEqual(t[0, 0, 1, 2, 2, 1, 0], 1)
        self.assertEqual(t[2, 0, 2, 3, 1, 0, 1], 1)
        self.assertEqual(t[1, 1, 3, 2, 1, 1, 0], 1)
        self.assertEqual(t[0, 0, 4, 2, 1, 0, 1], 1)
        report = {
            "late": {
                "two_hour20": {
                    "stale": {"eligible": 2, "change": 0},
                    "retained": {"eligible": 1, "change": 1},
                }
            }
        }
        summary = audit.verify(t, report)
        self.assertEqual(summary["observed_middle"][0][1][0], [1, 0, 1, 1, 0, 1])
        report["late"]["two_hour20"]["stale"]["change"] = 0.1
        with self.assertRaises(ValueError):
            audit.verify(t, report)
