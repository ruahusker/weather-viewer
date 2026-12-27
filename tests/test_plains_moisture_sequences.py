"""Do not open 2026 radar data in these synthetic verification checks."""

import unittest

import numpy as np

from scripts.fart_moisture import replay
from scripts.fart_moisture import sequence_run as r
from scripts.fart_moisture import sequence_verify as v


class MotionTests(unittest.TestCase):
    def test_initial_spin_matches_earlier_study(self) -> None:
        f = (
            np.random.default_rng(3022)
            .normal(0, 12, (4, r.WIDTH, r.WIDTH, 2))
            .astype("f")
        )
        f[:, :6, :6] = np.nan
        old = replay.noise({"issue": 516251}, "ABC", f, r.SEED)
        new = r.spin("ABC", 516251, f)
        self.assertTrue(np.isfinite(new.field).all())
        np.testing.assert_array_equal(new.field, old)
        saved = new.field
        r.advect(new, r.weather_wind(f[-1]))
        np.testing.assert_array_equal(saved, old)
        self.assertFalse(np.array_equal(new.field, saved))
        replayed = r.spin("ABC", 516251, f)
        r.advect(replayed, r.weather_wind(f[-1]))
        np.testing.assert_array_equal(new.field, replayed.field)

    def test_detects_a_trailing_storm_and_observation_gaps(self) -> None:
        x = np.zeros((60, 52), "f")
        y = x.copy()
        x[10:30, 12:28] = 26.0
        y[10:30, 20:36] = 25.0
        series0 = np.stack([x, x])
        series1 = np.stack([y, x])
        x[:10] = np.nan
        y[-10:] = np.nan
        births, pair, persist, keep = v.change(x, y, series0, series1)
        np.testing.assert_equal(births[0, :, 0:3], np.full((2, 3), 160))
        np.testing.assert_equal(births[1, :, 1:3], np.zeros((2, 2)))
        np.testing.assert_array_equal(
            keep[0], [40 * 52, 160, 160, 160, 160, 0, 160, 160]
        )
        np.testing.assert_array_equal(
            keep[1], [40 * 52, 160, 320, 160, 160, 160, 160, 160]
        )
        np.testing.assert_array_equal(persist, pair[0, 1])
        self.assertEqual(pair[0, 0, 1, 3], 320)
        self.assertEqual(pair[1, 0, 1, 3], 160)

    def test_event_requires_three_covered_echo_cells(self) -> None:
        t = np.zeros((64, 64), "f")
        p = np.zeros((*t.shape, 2), "f")
        t[32, 31:33] = 40
        stats = v.within20(t, p)
        self.assertTrue((stats[:, 1:] == 0.0).all())
        t[32, 33] = 24
        first = v.within20(t, p)
        self.assertGreater(first[0, 1], 0)
        self.assertEqual(first[1, 1], 0)
        self.assertEqual(first[0, 1], first[0, -1])
        t[32, 32] = np.nan
        self.assertLess(v.within20(t, p)[0, 0], first[0, 0])

    def test_covered_fraction_brier_is_pixel_weighted(self) -> None:
        p = np.array([[0.3, 0.10], [0.2, 0.1]])
        y = np.array([[0.6, 0.2], [0.4, 0.2]])
        w = np.array([20, 25])
        totals = v.amount(p, y, w)
        direct = np.sum(
            (p**2 * (w[:, None] * (1 - y)) + (1 - p) ** 2 * y * w[:, None]), axis=0
        )
        np.testing.assert_allclose(totals[:, 3], direct)
        np.testing.assert_allclose(totals[:, 0], 45)

    def test_scores_all_arms_on_the_same_mask(self) -> None:
        observed = np.zeros((r.TILE, r.TILE), dtype="f")
        observed[:12] = np.nan
        observed[25:55, 40:65] = 25
        maps = np.tile(np.nan_to_num(observed), (len(r.METHODS), 1, 1))
        item = {
            "valid": 100,
            "sites": "S",
            "leads": 18,
            "issues": 82,
            "at": [0, 0],
            "offset": 0,
            "support": np.isfinite(observed),
            "maps": maps,
            "near": np.zeros((*observed.shape, 2), "f"),
            "p": np.zeros((len(r.PREDICTORS), 25, 25, 8), "f"),
        }
        row = v.score(item, observed)
        self.assertEqual(
            row["scores"].shape, (len(r.METHODS), 4, len(v.metrics.TOTALS))
        )
        self.assertTrue((row["scores"][:, 1, 3] == 750).all())
        self.assertTrue((row["placed"][:, 0, 0] == 750).all())
        self.assertEqual(row["prob"].shape, (5, 12, 4))
        item["support"][20, 20] = False
        with self.assertRaises(ValueError):
            v.score(item, observed)
