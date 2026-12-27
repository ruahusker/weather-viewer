"""Short radar attribution and prospective forecast chronology checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

import numpy as np

from scripts.fart_moisture import following_inputs as following
from scripts.fart_moisture import tracked_grid as tracked


class Pairing(unittest.TestCase):
    def test_radar_absent_during_forecast_planning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            path = d / "design.json"
            copyfile(
                Path(__file__).resolve().parents[1]
                / "docs/fart-following-dates-20261227.json",
                path,
            )
            following.save(d)
            jobs = following.roster(d)
            self.assertEqual(len(jobs), 1800)
            self.assertEqual(sum(len(j["sites"]) for j in jobs), 18000)
            for j in jobs:
                self.assertEqual(j["lead"] + j["issue"], j["valid"])
                self.assertIn(j["offset"], range(3))
                self.assertTrue(all(set(s) == {"site"} for s in j["sites"]))
            path.write_text("{}")
            with self.assertRaises(ValueError):
                following.roster(d)

    def test_legacy_composite_handoff(self) -> None:
        a = np.array([27, -32, 40, 6, -32], dtype="f")
        b = np.array([-32, 27, 22, -32, -32], dtype="f")
        np.testing.assert_allclose(tracked.publication(4, a, b), [18, 9, 34, -32, -32])
        np.testing.assert_allclose(tracked.publication(5, a, b), [9, 18, 28, -32, -32])
        np.testing.assert_array_equal(tracked.publication(6, a, b), b)
        np.testing.assert_array_equal(tracked.publication(12, a, b), b)
        for h in [3, 13]:
            with self.assertRaises(ValueError):
                tracked.publication(h, a, b)

    def test_forecast_halo_is_never_a_radar_label(self) -> None:
        r, c = np.indices((80, 80))
        a, b = tracked.local(r.ravel() + 200, c.ravel() + 300, (240, 340))
        keep = tracked.scope(a, b).reshape(r.shape)
        self.assertEqual(np.count_nonzero(keep), (80 - 2 * tracked.MIN_MARGIN) ** 2)
        self.assertTrue(keep[30, 34])
        self.assertFalse(keep[0, 40])
        with self.assertRaises(ValueError):
            tracked.local(a, b, (226, 240))
        with self.assertRaises(ValueError):
            tracked.local(np.array([0, 0]), np.array([0, 0]), (0, 0))

    def test_noise_is_paired_by_site_and_issue(self) -> None:
        shape = (tracked.TILE, tracked.TILE, 2)
        flow = np.full(shape, 5.0, "f")
        a = tracked.texture("FSD", 501, 5, 777, flow)
        np.testing.assert_array_equal(a, tracked.texture("FSD", 501, 5, 777, flow))
        self.assertFalse(np.array_equal(a, tracked.texture("FSD", 502, 5, 777, flow)))
        self.assertFalse(np.array_equal(a, tracked.texture("FSD", 501, 5, 777, -flow)))
