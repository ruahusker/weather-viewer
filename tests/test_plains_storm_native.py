"""Time exclusion, reference reconstruction and map trust checks."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import (
    arrays,
    atmosphere,
    crossfit,
    native,
    native_draw,
    origin,
    protect,
)


def launch(t: int, leads: list[int]) -> tuple:
    times = np.asarray(leads)
    a = times[:, None].astype("f")
    s = np.array([1.0, 2.0, np.nan], dtype="f")
    d = atmosphere.Driver(t, times, s, a, a + 1, a + 2)
    z = {
        "times": np.array([0, 7]),
        "t": t,
        "obs": s[None],
        "observed": t - np.array([0, 1, 3, 6]),
        "sonde": (t - 2) // 12 * 12,
        "air": np.array([[123.0], [9.0]], dtype="f"),
        "surface": np.array([[123.0], [7.0]], dtype="f"),
        "raw": np.array([[123.0], [8.0]], dtype="f"),
    }
    return d, z


class NativeTest(unittest.TestCase):
    def test_no_duplicate_or_crossing(self) -> None:
        t = crossfit.boundary(2024) - 24
        found = origin.missing(
            t, np.array([4, 13, 16, 50]), np.array([0, 4, 10, 13, 16, 50])
        )
        np.testing.assert_array_equal(found, [7])
        with self.assertRaises(ValueError):
            origin.missing(t, np.array([14]), np.array([0, 5, 11]))

    def test_original_forecast_immutable(self) -> None:
        d, z = launch(450000, [0, 10, 11, 12, 13])
        r = origin.assemble(d, z)
        np.testing.assert_array_equal(r.times, [0, 7, 10, 11, 12, 13])
        for key in ("air", "surface", "raw"):
            a = getattr(r, key)
            np.testing.assert_array_equal(a[[0, 2, 3, 4, 5]], getattr(d, key))
            np.testing.assert_array_equal(a[1], z[key][1])
        self.assertEqual(d.times.tolist(), [0, 10, 11, 12, 13])

    def test_missing_anchor_and_wrong_sonde_rejected(self) -> None:
        d, z = launch(450000, [0, 10, 11, 12, 13])
        for key, value in [
            ("observed", z["observed"] + 1),
            ("sonde", z["sonde"] + 12),
            ("times", [7]),
            ("times", [0, 12]),
            ("times", [0, 14]),
        ]:
            with self.assertRaises(ValueError):
                origin.assemble(d, {**z, key: np.asarray(value)})

    def test_tail_follows_same_profile_line(self) -> None:
        d, z = launch(450000, [0, 48, 60])
        z["times"][1] = 54
        with patch.object(atmosphere, "bounds", return_value=(48, 65)):
            r = origin.assemble(d, z)
        np.testing.assert_array_equal(r.air[:, 0], [2.0, 50.0, 56.0, 62.0])

    def test_splits_with_embargo(self) -> None:
        t = crossfit.boundary(2022)
        end = crossfit.boundary(2023)
        h = np.asarray(
            [
                t - 210,
                t - 195,
                t - 10,
                t + 80,
                end + 167,
                end + 168,
                crossfit.boundary(2024) + 4,
            ]
        )
        y = np.asarray([2021, 2021, 2021, 2022, 2023, 2023, 2024])
        lead = np.asarray([35, 43, 6, 42, 16, 38, 42])
        d = arrays.Corpus(np.empty(0), np.empty(0), h, lead, y, np.empty(0))
        rows, test = crossfit.split(d, 2022)
        np.testing.assert_array_equal(rows, [0, 5])
        np.testing.assert_array_equal(test, [3])
        lead[2] = 15
        with self.assertRaises(ValueError):
            crossfit.split(d, 2022)

    def test_validation_cannot_update_weights(self) -> None:
        h = np.asarray([crossfit.boundary(year) + 224 for year in crossfit.YEARS])
        d = arrays.Corpus(
            np.empty(0),
            np.empty(0),
            h,
            np.full(5, 44),
            np.array(crossfit.YEARS),
            np.empty(0),
        )
        for y in crossfit.YEARS:
            rows, test = crossfit.split(d, y)
            self.assertNotIn(y, d.year[rows])
            self.assertNotIn(2024, d.year[rows])
            self.assertEqual(d.year[test].tolist(), [y])
        with self.assertRaises(ValueError):
            crossfit.split(d, 2025)

    def test_no_site_or_hour_swap(self) -> None:
        s, h = np.asarray(["DVN", "INX"]), np.array([38, 48])
        obj = native_draw.Excluded.__new__(native_draw.Excluded)
        obj.data = {22: (s, h, np.ones((2, 32, 32, 6), "f2"))}
        self.assertEqual(obj.get(22, s, h).dtype, np.float32)
        for a, b in [(s, h + 1), (s[::-1], h)]:
            with self.assertRaises(ValueError):
                obj.get(22, a, b)

    def test_native_layout_and_identity(self) -> None:
        z = {
            "issue": 22,
            "method": "a",
            "site": np.array(["DVN"]),
            "lead": np.array([38]),
            "weather": np.ones((1, 128, 128, 14), "f2"),
            "mask": np.ones((1, 128, 128), bool),
            "noise": np.zeros((1, 128, 128), "f"),
        }
        native.validate(z, 22, [("DVN", 38)], "a")
        for t, k in [(23, "a"), (22, "b")]:
            with self.assertRaises(ValueError):
                native.validate(z, t, [("DVN", 38)], k)

    def test_mix_linear_power_and_exact_endpoints(self) -> None:
        a = np.array([-10, 20, 35, 0, 10, 29], "f")
        b = np.array([20, 10, 35, 9, 5, 30], "f")
        p = np.array([0.5, 0.5, 0.01, 0.001, 0, 1])
        z = protect.mix(a, b, p)
        self.assertAlmostEqual(z[0], 10 * np.log10(50), places=4)
        self.assertAlmostEqual(z[1], 10 * np.log10(55), places=4)
        np.testing.assert_array_equal(z[2:], [35.0, 0.0, 10.0, 30.0])
        with self.assertRaises(ValueError):
            protect.mix(a, b, p * 2.0)
        with self.assertRaises(ValueError):
            protect.mix(a, b - 1, p)

    def test_preserve_edges_and_existing_activity(self) -> None:
        a = np.full((2, 128, 128), -10, "f")
        a[1, 20:100, 20:100] = 23
        mask = np.ones_like(a, bool)
        mask[:, :, 0] = False
        b = a.copy()
        b[:, 40:80, 40:80] = 26
        b[1, 42:46, 42:46] = 17
        m = protect.apply(a, b, mask, list(protect.METHODS))
        for v in m.values():
            np.testing.assert_array_equal(v[0], b[0])
            np.testing.assert_array_equal(v[~mask], a[~mask])
            self.assertTrue(np.all(v >= np.minimum(a, b)))
            self.assertTrue(np.all(v <= np.maximum(a, b)))
        self.assertEqual(m["add"][1, 43, 43], 17.0)
        self.assertGreater(m["storm"][1, 43, 43], 20.0)
        b[0, 0, 0] = 21
        with self.assertRaises(ValueError):
            protect.apply(a, b, mask, ["storm"])


if __name__ == "__main__":
    unittest.main()
