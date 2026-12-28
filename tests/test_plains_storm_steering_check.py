"""Test frozen steering histories, exposure and shared coverage."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import steering_check as study


class Wind(unittest.TestCase):
    def setUp(self) -> None:
        self.b = np.zeros((3, 128, 128), "f")
        self.b[0, 50:68, 40:55] = 20
        self.b[1, 50:68, 46:61] = 20
        self.b[2, 50:68, 52:67] = 20
        self.h = np.arange(36, 39)
        self.s = np.array(["TLX"] * 3)
        self.mask = np.ones_like(self.b, bool)
        self.wx = np.zeros((3, 32, 32, 1), "f")
        self.wind = np.zeros((128, 128, 2), "f")
        self.wind[..., 0] = 6

    def forecast(self) -> np.ndarray:
        with patch.object(
            study.transport, "wind", return_value=(self.wind, self.mask[0])
        ):
            return study.move(self.b, self.h, self.s, self.mask, self.wx)[0]

    def test_transport_direction_and_clock(self) -> None:
        z = self.forecast()
        for i in range(2):
            d = (i + 1) * 6
            np.testing.assert_array_equal(z[0, i], self.b[1 - i] >= 20)
            self.assertTrue((z[1, i, :, :d] == study.UNKNOWN).all())
            self.assertTrue((z[2, i, :, -d:] == study.UNKNOWN).all())
            np.testing.assert_array_equal(z[1, i, :, d:], self.b[2, :, d:] >= 20)
            np.testing.assert_array_equal(z[2, i, :, :-d], self.b[1 - i, :, d:] >= 20)
            # A 15-cell-wide echo still overlaps the reversed one after 12 cells.
            self.assertEqual(
                int(((z[2, i] == 1) & (self.b[2] >= 20)).sum()),
                18 * max(0, 15 - 2 * d),
            )
        # The endpoint field cannot influence the earlier forecasts.
        self.b[2] = 100
        np.testing.assert_array_equal(self.forecast(), z)
        self.h[2] += 1
        with self.assertRaises(ValueError):
            self.forecast()

    def test_exposure_and_timing(self) -> None:
        a = study.score(self.b[2], self.b[2], self.forecast())
        for i in range(2):
            for j in range(2):
                n = 128 * (128 - 6 * (i + 1) * (j + 1))
                k = 3 + j
                np.testing.assert_array_equal(a[i, j, :k, 2], n)
                np.testing.assert_array_equal(a[i, j, :k, 3], 270)
                np.testing.assert_array_equal(a[i, j, 0], a[i, j, 2])
        out = study.summarize(np.stack([a] * 4), np.array([1, 1, 2, 178]))
        self.assertEqual(out["weeks"], 2)
        for k in ("1h_forward", "1h_common", "2h_forward", "2h_common"):
            self.assertEqual(out[k]["advect"]["fss33"], 1.0)
            self.assertEqual(out[k]["advect"]["csi"], 1.0)
            self.assertGreater(out[k]["vs_static"]["change"], 0)
        self.assertLess(
            out["2h_common"]["reverse"]["csi"], out["2h_common"]["advect"]["csi"]
        )
        self.assertNotIn("reverse", out["1h_forward"])

    def test_missing_wind_and_no_radar(self) -> None:
        self.mask[:] = False
        z = self.forecast()
        self.assertTrue((z == study.UNKNOWN).all())
        out = study.score(self.b[2], self.b[2], z)
        self.assertTrue((out[..., 2:] == 0).all())
        a = study.summarize(out[None], np.array([121]))
        self.assertEqual(a["1h_common"]["reverse"]["coverage"], 0.0)
        self.assertIsNone(a["1h_common"]["advect"]["csi"])
        self.assertIsNone(a["1h_common"]["vs_reverse"]["change"])
        out = study.score(np.full_like(self.b[2], np.nan), self.b[2], z)
        self.assertFalse(out.any())

    def test_masks_and_pins(self) -> None:
        z = self.forecast()
        z[1, :, 50:68, 52:67] = study.UNKNOWN
        v = study.score(self.b[2], self.b[2], z)
        self.assertEqual(v[1, 1, 1, 1], 270)
        self.assertEqual(v[1, 1, 1, 3], 0)
        v[1, 0, 0, 3] += 1
        with self.assertRaises(ValueError):
            study.summarize(v[None], np.array([0]))
        z[1, 0, 0, 0] = 7
        with self.assertRaises(ValueError):
            study.score(self.b[2], self.b[2], z)
        with self.assertRaises(ValueError):
            study.policy("reserve")
