"""Exact 6-to-15 km interpolation, tail support, and coverage regressions."""

import unittest

import numpy as np

from scripts.fart_unified import patches as p


class Footprints(unittest.TestCase):
    def test_phase_and_area(self) -> None:
        for at in range(100, 110):
            center = p.nodes(at)
            self.assertTrue(np.all(center % 5 == 2))
            self.assertLessEqual(center[0], at - 62)
            self.assertGreaterEqual(center[-1], at + 62)
            offset = at // 2 * 2 + 1 - 80
            ids, bilinear, weight, interp = p.stencil(at, offset)
            for m in (bilinear, weight, interp):
                np.testing.assert_allclose(m.sum(-1), 1)
            np.testing.assert_allclose(((offset + ids * 2) * bilinear).sum(-1), center)
            np.testing.assert_allclose(
                interp @ center, at - 62 + np.arange(32) * 4, atol=1e-4
            )
            # Two interior centers in a 10-cell period tap 3 out of 5 source centers.
            used = {
                int(k)
                for row, w in zip(ids[5:7], bilinear[5:7], strict=True)
                for k, f in zip(row, w, strict=True)
                if f > 0
            }
            self.assertEqual(len(used), 3)
        with self.assertRaises(ValueError):
            p.stencil(100, 20)

    def test_measured_tracer_does_not_vanish(self) -> None:
        geo = p.geometry((100, 100), (21, 21), np.ones((28, 28), bool))
        ids = geo.ids[6:16, 6:16]
        mask = np.zeros((80, 80), bool)
        mask.ravel()[ids.ravel()] = True
        touched = np.zeros_like(mask)
        # Neighbors outside this region may sample a shared boundary column.
        touched.ravel()[geo.ids[geo.point > 0]] = True
        values = (~touched) & mask
        f = np.zeros((1, 80, 80, 23), "f")
        f[0, :, :, 22] = values
        stats = geo.summarize(f, mask)[0]
        self.assertFalse(stats[0, :, :, 0].any())
        self.assertGreater(stats[2, :, :, 5].max(), 1.0)
        self.assertGreater(stats[2, :, :, 10].max(), 1.0)
        self.assertGreater(stats[2, :, :, 15].max(), 0.0)
        self.assertTrue(np.isfinite(stats).all())

    def test_point_matches_original_kernel(self) -> None:
        import cv2

        for at in ((102, 109), (105, 108)):
            offset = tuple(v // 2 * 2 + 1 - 80 for v in at)
            geo = p.geometry(at, offset, np.ones((28, 28), bool))
            field = np.random.default_rng(53).normal(size=(80, 80)).astype("f")
            y, x = [(p.nodes(i) - j) / 2 for i, j in zip(at, offset, strict=True)]
            xx, yy = np.meshgrid(x.astype("f"), y.astype("f"))
            truth = cv2.remap(field, xx, yy, cv2.INTER_LINEAR)
            np.testing.assert_allclose(
                (field.ravel()[geo.ids] * geo.point).sum(-1), truth, atol=1e-6
            )

    def test_one_box_against_hand_counts(self) -> None:
        x = np.zeros((1, 4, 5), "f")
        x[0, :, 0] = [0, 0.1, 0.4, 3]
        w = np.array([[0.5, 0.2, 0.25, 0.05]], "f")
        self.assertAlmostEqual(p.percentile(x, w)[0, 0], 0.4)
        out = p.reduce(x, w, "tail")[0]
        self.assertAlmostEqual(out[0], np.arcsinh(0.27 / 0.25), places=6)
        self.assertAlmostEqual(out[5], np.arcsinh(3 / 0.25), places=6)
        self.assertAlmostEqual(out[10], np.arcsinh(0.4 / 0.25), places=6)
        self.assertAlmostEqual(out[15], 0.30)
        w[0, 3] = 0
        self.assertAlmostEqual(
            p.reduce(x, w, "tail")[0, 5], np.arcsinh(0.4 / 0.25), places=6
        )
        self.assertFalse(p.reduce(x, w * 0, "tail").any())

    def test_missing_and_invalid(self) -> None:
        g = p.geometry((100, 101), (21, 21), np.zeros((28, 28), bool))
        a = np.ones((1, 80, 80, 23), "f")
        self.assertFalse(g.summarize(a, np.ones((80, 80), bool)).any())
        a[0, 1, 3, 6] = np.nan
        with self.assertRaises(ValueError):
            p.forcing(a)
        with self.assertRaises(ValueError):
            p.reduce(np.ones((6, 5)), np.ones((6,)), "unknown")
