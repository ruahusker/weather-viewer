"""Check two velocity sources, temporal boundaries and forecast-only inputs."""

import unittest

import numpy as np

from scripts.fart_unified import (
    choices,
    lagged,
    parcel,
    transport,
    wind_archive,
    wind_rank,
)


class TestWindowWind(unittest.TestCase):
    def setUp(self):
        b = np.zeros((3, 128, 128), "f")
        b[:, 55:68, 62:80] = 18
        b[:, 63:66, 62:67] = 24
        self.row = choices.Pair(
            480000,
            np.array(["KXXX"] * 3),
            np.array([36, 37, 38]),
            b,
            b.copy(),
            np.ones(b.shape, bool),
            np.empty((3, 0)),
        )
        old = b.copy()
        old[:, 63:66, 62:69] = 21
        old[:, 55:65, 42:52] = 21
        self.prior = np.repeat(lagged.encode(old, self.row.mask)[:, None], 2, axis=1)
        sz = parcel.SIZE
        wind = np.zeros((1, 5, sz, sz, 2), "f")
        valid = np.ones((1, sz, sz), bool)
        at = np.array([[183, 291]])
        self.native = (wind, valid, at, at // 2 * 2 + 1 - sz)
        uv = np.zeros((3, 32, 32, 2), "f")
        self.pressure = (np.arange(3), uv, np.ones((3, 32, 32), bool))

    def test_constant_wind_same_displacements(self):
        self.native[0][..., 0] = 10
        self.pressure[1][..., 0] = 12
        a = wind_rank.predict(self.row, self.prior, self.native, True)
        b = wind_rank.predict(self.row, self.prior, self.pressure, False)
        for k in a:
            np.testing.assert_equal(a[k], b[k])
            np.testing.assert_equal(
                np.sort(a[k].reshape(3, -1)), np.sort(self.row.m.reshape(3, -1))
            )
        self.assertGreater(int((a["only"] != self.row.m).sum()), 0)

    def test_no_future_wind_and_no_change_in_weaker_leads(self):
        self.native[0][:, :3, ..., 0] = 10
        a = wind_rank.predict(self.row, self.prior, self.native, True)
        self.native[0][:, 3:, ..., 0] = -12
        b = wind_rank.predict(self.row, self.prior, self.native, True)
        for k in a:
            np.testing.assert_equal(a[k][0], b[k][0])
        self.row.h[:] = [33, 34, 35]
        self.prior.fill(lagged.UNKNOWN)
        for v in wind_rank.predict(self.row, self.prior, self.native, True).values():
            np.testing.assert_equal(v, self.row.m)

    def test_no_unknown_wind_or_history_as_dry(self):
        self.pressure[-1][:] = False
        for v in wind_rank.predict(self.row, self.prior, self.pressure, False).values():
            np.testing.assert_equal(v, self.row.m)
        self.prior[0, 0, 64, 63] = lagged.UNKNOWN
        with self.assertRaises(ValueError):
            wind_rank.predict(self.row, self.prior, self.pressure, False)

    def test_projected_storage_matches_original(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        f = transport.f
        g = np.zeros((32, 32, len(f.WX)), "f")
        g[..., transport.VALID] = 1
        g[..., f.WX.index("above700")] = 1
        g[..., f.WX.index("u700")] = np.arange(32, dtype="f") / 32
        g[:3, :, transport.VALID] = 0
        proj = np.broadcast_to(np.array([1.0, 0.0, 0.0, 1.0], "f"), (32, 32, 4))
        with patch.object(f, "tile", return_value=SimpleNamespace(projection=proj)):
            actual = wind_archive.expand(*transport.steering(g, proj))
            expected = transport.wind(g, "KXXX")
            for v, w in zip(actual, expected, strict=True):
                np.testing.assert_equal(v, w)
