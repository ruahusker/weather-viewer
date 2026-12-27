"""Support, intensity and orientation checks for private reflectivity trials."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.fart_moisture import distribution as dist


class EchoSynthesis(unittest.TestCase):
    def setUp(self) -> None:
        self.mask = np.ones((64, 64), bool)
        self.mask[0] = False
        self.p = np.array([0.45, 0.35, 0.08, 0.02, 0.76, 0.6, 0.35, 0.05], "f")
        self.pred = np.tile(self.p, (*self.mask.shape, 1))
        self.noise = np.random.default_rng(52).normal(size=self.mask.shape).astype("f")
        self.wx = np.zeros((*self.mask.shape, 5), "f")
        self.wx[..., 3:] = np.nan
        self.wx[..., 0] = 0.22

    def test_anchors_and_monotonicity(self) -> None:
        quantile = np.linspace(0.99, 0.0001, 64, dtype="f")
        quantile[:4] = self.p[:4]
        image = dist.synthesize(
            self.pred[..., :4], np.tile(quantile, (64, 1)), self.mask
        )
        np.testing.assert_array_equal(image[1, :4], dist.LEVELS)
        self.assertTrue((np.diff(image[2, 4:]) >= 0).all())
        self.assertTrue((image[0] == dist.gen.CLEAR_DBZ).all())
        self.assertLessEqual(image.max(), 63)
        with self.assertRaises(ValueError):
            dist.synthesize(self.pred[..., 3::-1], self.noise, self.mask)

    def test_geography_and_head_identity(self) -> None:
        p = np.tile(self.p, (4, 5, 1))
        ok = np.ones((4, 5), bool)
        ok[0] = False
        p[0] = 0.0
        result = dist.probabilities(p, ok, (18, 23), 2)
        self.assertEqual(result.max(axis=-1)[2, 2], 0.0)
        np.testing.assert_allclose(result[3], np.tile(self.p, (23, 1)), rtol=3e-6)
        np.testing.assert_array_equal(result[7, 7], self.p)
        for j in (0, 3, 4):
            changed = p.copy()
            changed[2, 3, j] = 1
            if j == 4:
                changed[2, 3, j] = 0
            with self.assertRaises(ValueError):
                dist.probabilities(changed, ok, (18, 23), 2)

    def test_orientation_tracks_local_front(self) -> None:
        row, col = np.indices(self.mask.shape, dtype="f")
        # With a uniform field the orientation is undefined and has no effect.
        np.testing.assert_array_equal(dist.bands(row * 0, self.noise), self.noise)
        for front, axis in ((row, 1), (col, 0)):
            result = dist.bands(front, self.noise)
            along = np.std(np.diff(result, axis=axis))
            normal = np.std(np.diff(result, axis=1 - axis))
            self.assertLess(along, normal * 0.85)
            np.testing.assert_allclose(
                result, dist.bands(-front, self.noise), atol=0.01
            )

    def test_no_unsupported_or_dry_leakage(self) -> None:
        sharp = np.full(self.mask.shape, dist.gen.CLEAR_DBZ, "f")
        state = dist.Structure.prepare(self.mask, self.noise, sharp, self.wx)
        s = dist.Synthesis(dry=0.78, align=0.8, core_anchor=1, transition=0.4)
        self.assertTrue((s.predict(state, self.pred * 0) == dist.gen.CLEAR_DBZ).all())
        wet = s.predict(state, self.pred)
        self.assertTrue(np.isfinite(wet).all())
        self.assertTrue(np.all(wet[~self.mask] == dist.gen.CLEAR_DBZ))
        self.assertGreater((wet >= 20).sum(), 0)
        self.assertLessEqual(wet.max(), s.cap)
        anchored = s.predict(
            replace(state, sharp=np.full(self.mask.shape, 48, "f")), self.pred
        )
        self.assertGreater(anchored[self.mask].min(), 40)
        self.assertTrue((anchored[~self.mask] == dist.gen.CLEAR_DBZ).all())
        unanchored = replace(s, core_anchor=0)
        marginal = self.pred * 0.3
        empty = replace(state, rain=np.zeros_like(self.noise))
        self.assertTrue(
            np.all(
                unanchored.predict(empty, marginal)
                <= unanchored.predict(state, marginal)
            )
        )

    def test_invalid_fields_fail_closed(self) -> None:
        for kwargs in (
            {"align": 2},
            {"texture": -1},
            {"dry": np.nan},
            {"small": 0.8, "broad": 0.4},
        ):
            with self.assertRaises(ValueError):
                dist.Synthesis(**kwargs)
        with self.assertRaises(ValueError):
            dist.Structure.prepare(self.mask, self.noise, self.noise, self.wx - 1)
        with self.assertRaises(ValueError):
            dist.Synthesis().target(self.pred * 2)
