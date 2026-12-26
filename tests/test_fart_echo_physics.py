"""Checks for the private FART physics pilot."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import fart_echo_humidity as humidity
from scripts import fart_echo_physics as replay
from scripts import score_fart_echo_physics as score


class EchoResearchTests(unittest.TestCase):
    def test_saturation_calibration_excludes_verification_targets(self) -> None:
        dev = np.array([[95, 60, 65], [60, 10, 10]], dtype=float)
        test = np.array([[93, 65, 65], [25, 60, 65]], dtype=float)
        first = humidity.verify(dev, test)["blended"]
        test[1, 0] = 94
        second = humidity.verify(dev, test)["blended"]
        self.assertEqual(first["probabilities"], second["probabilities"])
        self.assertAlmostEqual(first["probabilities"][13], 11 / 21)
        self.assertNotEqual(first["calibrated_brier"], second["calibrated_brier"])

    def test_whole_patches_and_range(self) -> None:
        index = np.arange(128 * 128).reshape(128, 128)
        ids = replay.blocks(index)
        self.assertEqual(ids.shape, (48, 121, 1))
        self.assertEqual(len(np.unique(ids)), ids.size)
        y, x = np.unravel_index(ids, index.shape)
        distances = np.hypot(y - 63.5, x - 63.5) * 3
        self.assertGreaterEqual(distances.min(), 15)
        self.assertLessEqual(distances.max(), 150)

    def test_buried_layers_inert_and_convergence_sign(self) -> None:
        lon, lat = replay.train._tile_lonlat(-100.0, 40.0)
        geometry = replay.Geometry.from_centers(lon, lat, np.ones_like(lat, bool))
        ground = np.tile(np.array([800, 10, 8, 0, 0, 1950], np.float32), (lon.size, 1))
        ground[:, 3] = -(lon.ravel() + 100) * 4
        air = np.tile(ground[:, None, 1:], (1, 8, 1))
        air[:, 2, :] += [-8, -9, 0, 0, 1100]
        air[:, 3, :] += [-20, -25, 0, 0, 3500]
        before = replay.diagnostics(geometry, ground, air, ground[:, 0])
        air[:, :2] = np.nan
        after = replay.diagnostics(geometry, ground, air, ground[:, 0])
        for i, j in zip((*before[:4], *before[4]), (*after[:4], *after[4])):
            np.testing.assert_array_equal(i, j)
        self.assertTrue((after[4][2] > 0).all())
        self.assertTrue((after[4][3] > 0).all())

    def test_correction_cannot_create_echo_or_exceed_cap(self) -> None:
        raw = np.array([[[-32.0, 5.0, 20.0, 35.0, 75.0]]])
        for sign in (-1, 1):
            changes = {
                t: {"combined": np.array([[sign * 10.0]]), "control": np.zeros((1, 1))}
                for t in score.THRESHOLDS
            }
            new = score.adjust(raw, changes)
            np.testing.assert_array_equal(raw >= 5, new >= 5)
            self.assertLessEqual(np.abs(new - raw).max(), 3)
            self.assertLessEqual(new.max(), 75)

    def test_intercept_and_known_fraction_brier(self) -> None:
        x = np.zeros((10, 1))
        fit = score.fit(x, np.arange(10) < 2)
        np.testing.assert_allclose(score.expit(score.logits(fit, x)), 0.2)
        # Perfect sharp forecast, uniform 50% probabilities, alternating dry and 25% wet.
        z = {
            "design": x,
            "keys": {"a": 0},
            "pred": np.tile([35.0, 0.0, 0.0, 0.0], (10, 1, 1)),
        }
        z["pred"][::2] = 0
        z["obs"] = z["pred"].copy()
        model = {"fields": ["a"], "mean": [0], "scale": [1], "beta": [0, 0]}
        fits = {t: dict.fromkeys(score.GROUPS, model) for t in score.THRESHOLDS}
        stats = score.aggregate(z, fits)
        result = score.report([stats[35]], np.arange(10) * 168)
        self.assertEqual(result["combined"]["brier"], 0.25)
        self.assertEqual(result["combined"]["fraction_mse"], 0.15625)
        self.assertEqual(result["sharp"]["csi"], 1.0)
        self.assertEqual(result["sharp"]["fss33"], 1.0)
        self.assertEqual(result["delta_fss33"], [0.0, 0.0, 0.0])

    def test_rejects_different_verification_times(self) -> None:
        with TemporaryDirectory() as folder:
            for hour in score.LEADS[:2]:
                np.savez(
                    Path(folder) / f"2025-{hour}.npz",
                    day=[20250107],
                    valid=[hour],
                    obs=np.zeros((1, 1, 121)),
                    pred=np.zeros((1, 1, 121)),
                    x=np.zeros((1, 1, 17)),
                    names=replay.FEATURES,
                    site=["ABC"],
                )
            with self.assertRaisesRegex(ValueError, "Unmatched valid"):
                score.load(Path(folder), 2025)
