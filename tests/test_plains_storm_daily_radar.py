"""Forecast-free daily radar export and repeated observation tests."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_unified import daily_rescore as score
from scripts.fart_unified import daily_targets as dt
from scripts.fart_unified import polar_fields


class DailyQuality(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.key = dt.key("DMX", 482300)
        self.path = self.d / (self.key + ".npz")
        self.method = "b" * 64
        self.y = np.full((128, 128), -32, "f")
        self.y[:2] = np.nan
        self.y[20, 40:43] = 20

    def test_filter_year_and_key(self) -> None:
        for site, t in [
            ("DMX", 492200),
            ("DMX", 470000),
            ("..x", 482300),
            ("KDMX", 482300),
        ]:
            with self.assertRaises(ValueError):
                dt.key(site, t)
        np.savez(
            self.path,
            method=self.method,
            site="DMX",
            tick=482300,
            center=dt.center("DMX"),
            y=self.y,
        )
        manifest = {"method": self.method, "files": {self.key: dt.digest(self.path)}}
        (args,) = dt.tasks(self.d, self.d, manifest, "sig")
        np.testing.assert_array_equal(args[-1], self.y)
        with self.assertRaises(ValueError):
            dt.verify(self.path, self.key, "other")
        self.path.write_bytes(b"lost")
        with self.assertRaises(ValueError):
            list(dt.tasks(self.d, self.d, manifest, "sig"))

    def measurements(self) -> score.Measurements:
        flags = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], bool)
        np.savez(
            self.path,
            bits=polar_fields.pack(flags),
            key=self.key,
            method=self.method,
            sha="d" * 64,
            source=hashlib.sha256(self.y.tobytes()).hexdigest(),
        )
        m = score.Measurements.__new__(score.Measurements)
        m.rec = {"files": {self.key: dt.digest(self.path)}, "method": self.method}
        m.path = self.d
        m.used = set()
        m.seen = set()
        m.n = m.positive = 0
        return m

    def test_scoring_a_repeated_exposure(self) -> None:
        m = self.measurements()
        for _ in range(2):
            x = m.one("DMX", 482300, self.y)
            np.testing.assert_array_equal(
                np.isnan(x), np.broadcast_to(np.isnan(self.y), x.shape)
            )
            np.testing.assert_array_equal((x >= 20).sum((1, 2)), [3, 2, 1, 1])
        self.assertEqual((len(m.used), len(m.seen), m.n, m.positive), (1, 1, 2, 2))
        with self.assertRaises(ValueError):
            m.complete()

    def test_clear_missing_and_changed(self) -> None:
        m = self.measurements()
        blank = np.full_like(self.y, np.nan)
        self.assertTrue(np.isnan(m.one("DMX", 482301, blank)).all())
        clear = np.zeros_like(self.y)
        self.assertTrue((m.one("DMX", 482302, clear) == 0).all())
        self.assertEqual(m.n, 1)
        with self.assertRaises(ValueError):
            m.one("DMX", 482300, clear)
        with self.assertRaises(ValueError):
            m.one("DMX", 482300, self.y + 1)
        self.path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            m.one("DMX", 482300, self.y)

    def test_balance_same_site_and_hour(self) -> None:
        w = score.exposure(
            np.array(["DMX", "DMX", "DIX", "DMX"]), np.array([11, 12, 11, 11])
        )
        np.testing.assert_array_equal(w, [0.5, 1, 1, 0.5])
        with self.assertRaises(ValueError):
            score.exposure(np.array(["DMX"]), np.array([11, 12]))
