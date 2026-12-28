"""Count eligibility and measured coverage without altering any forecasts."""

import unittest

import numpy as np

from scripts.fart_unified import choices
from scripts.fart_unified import formation_reach as r


class TestReach(unittest.TestCase):
    def setUp(self):
        self.h = np.array([36, 37, 38, 40, 41, 42])
        self.site = np.array(["KONE"] * 3 + ["KTWO"] * 3)
        self.b = np.zeros((6, 128, 128), "f")
        self.mask = np.ones_like(self.b, bool)
        self.mask[:, :, 0] = False
        self.p = np.zeros((6, 32, 32, 6), "f")
        self.p[..., :2] = 0.5
        self.row = choices.Pair(
            490000, self.site, self.h, self.b, self.b.copy(), self.mask, self.p
        )
        self.y = self.b.copy()
        self.y[:, 80, 80] = 20
        self.y[2, 61, 62] = np.nan
        self.y[0, 44, 44] = np.nan
        self.groups = r.masks(self.y, self.mask, self.mask, self.site, self.h)

    def test_onset(self):
        self.assertFalse(self.groups[::3, 1].any())
        self.assertTrue(self.groups[1, 1, 0, 49, 49])
        self.assertFalse(self.groups[1, 1, 0, 44, 44])
        self.assertFalse(self.groups[1, 1, 0, 80, 80])
        self.assertFalse(self.groups[:, :, :, :, 0].any())
        self.assertEqual(int(self.groups[:, 0, 1].sum()), 6)
        self.assertFalse(self.groups[:, 2].any())

    def test_penalty_and_admission(self):
        a = r.gates(self.row, self.p, self.b, self.b)
        high = r.gates(self.row, self.p, np.ones_like(self.b), self.b)
        self.assertTrue(a[3][:, 80, 80].all())
        self.assertFalse(high[3].any())
        out = self.b.copy()
        out[:, 80, 80] = 22
        counts = r.count(self.row, self.mask, high[3], a, out, self.groups)
        for name in ("newly_eligible", "new20", "new20_outside_parent", "issued20"):
            np.testing.assert_equal(counts[:, 0, 1, r.NAMES.index(name)], 1)
        with self.assertRaises(ValueError):
            r.count(self.row, self.mask, high[3], high, out, self.groups)

    def test_lowered_probability_and_geography(self):
        self.p[..., 1] = 0.01
        a = r.gates(self.row, self.p, self.b, self.b)
        self.assertFalse(a[-1].any())
        counts = r.count(self.row, self.mask, self.mask, a, self.b, self.groups)
        self.assertFalse(counts[:, :, :, r.NAMES.index("new20")].any())
        np.testing.assert_equal(
            counts[:, 0, 1, r.NAMES.index("removed_eligibility")], 1
        )
        self.y[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            r.masks(self.y, self.mask, self.mask, self.site, self.h)

    def test_dry_trace_and_identity(self) -> None:
        import tempfile
        from pathlib import Path

        from scripts.fart_unified import formation_maps as m

        raw = self.b.copy()
        raw[:, :, 0:7] = [33, 28, 21, 22, 4, 20, 8]
        dry = self.mask.copy()
        dry[:, :, 5] = False
        blended = raw.copy()
        blended[:, :, 2] = 19
        fixed = blended.copy()
        fixed[:, :, 3] = 0
        h = self.h.copy()
        h[0] = 15
        v = m.sample(raw, blended, fixed, dry, self.mask, h)
        self.assertFalse(v["raw"][0].any())
        np.testing.assert_array_equal(v["raw"][1, 1, :7], [0, 28, 21, 22, 0, 0, 8])
        np.testing.assert_array_equal(v["phase"][1, 1, :7], [0, 15, 5, 3, 0, 0, 5])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.npz"
            args = (path, self.row, "tail", "record", dry, [(raw, blended)], fixed)
            pin = m.capture_file(*args)
            self.assertEqual(m.capture_file(*args), pin)
            raw[1, 0, 1] = 29
            with self.assertRaises(ValueError):
                m.capture_file(*args)
            fixed[1, 2, 2] = 20
            with self.assertRaises(ValueError):
                m.sample(raw, blended, fixed, dry, self.mask, h)

    def test_collect_without_changing_the_map(self) -> None:
        from unittest import mock

        from scripts.fart_unified import formation_maps as m

        wx = np.zeros((len(self.h), 32, 32, 128), "f")
        raw = np.full_like(self.b, 23)
        tracks = []
        with (
            mock.patch.object(m.draft, "execute", return_value=raw),
            mock.patch.object(m.tendency, "support", return_value=self.b),
        ):
            a = m.draw(None, self.row, self.p, wx, None, None)
            b = m.draw(None, self.row, self.p, wx, None, None, capture=tracks)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(tracks), 1)
        np.testing.assert_array_equal(tracks[0][0], raw)
