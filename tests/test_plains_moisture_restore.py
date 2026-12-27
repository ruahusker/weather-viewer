"""Safety and locality of the short-lead echo intensity study."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from scripts.fart_moisture import tracked_blend as tb
from scripts.fart_moisture import tracked_score


def inputs() -> tuple[np.ndarray, ...]:
    g = np.random.default_rng(92175)
    upper = np.round(g.uniform(-21, 52, (3, 26, 37)), 2)
    upper = np.where(upper < 5, -32, upper).astype("f")
    return (
        *upper,
        g.uniform(0, 0.9, upper.shape[1:]).astype("f"),
        g.uniform(0, 0.02, upper.shape[1:]).astype("f"),
    )


class Restoration(unittest.TestCase):
    def test_no_input_change_strong_echo_or_halo(self) -> None:
        args = inputs()
        for x in args:
            x.flags.writeable = False
        a, b, c = args[:3]
        same = c >= 34
        absent = (b == -32) & (c == -32)
        for name, method in {**tb.retention(), **tb.structures()}.items():
            for h in (4, 5, 6, 7, 8, 9, 11, 12):
                with self.subTest(name=name, h=h):
                    z = method.predict(h, *args)
                    self.assertTrue(np.isfinite(z).all())
                    self.assertTrue(((z == -32) | (z >= 5)).all())
                    self.assertTrue((z <= np.maximum.reduce([a, b, c]) + 0.001).all())
                    self.assertTrue((z[absent] == -32).all())
                    np.testing.assert_array_equal(z[same], c[same])
                    np.testing.assert_array_equal(z >= 34, same)
                    if isinstance(method, tb.Detail) and h >= method.fade_to:
                        np.testing.assert_array_equal(z, c)

    def test_no_dependence_on_disconnected_region(self) -> None:
        f = inputs()
        for method in tb.structures().values():
            before = method.predict(6, *f)
            g = [x.copy() for x in f]
            for x in g[:3]:
                x[:, :12] = 56
            now = method.predict(6, *g)
            np.testing.assert_array_equal(
                before[:, 12 + method.radius :], now[:, 12 + method.radius :]
            )

    def test_weak_floor_requires_local_evidence_and_cannot_make_cores(self) -> None:
        f = inputs()
        arms = tb.fringes()
        for h in range(4, 13):
            base = arms["band"].predict(h, *f)
            for name, method in arms.items():
                z = method.predict(h, *f)
                with self.subTest(name=name, h=h):
                    self.assertTrue((z >= base).all())
                    np.testing.assert_array_equal(z[z >= 18], base[z >= 18])
                    np.testing.assert_array_equal(z >= 20, base >= 20)
                    self.assertTrue((z[z > base] <= f[0][z > base]).all())
                    if h == 12:
                        np.testing.assert_array_equal(z, f[2])

    def test_study_interior_matches_full_grid(self) -> None:
        a, b, c, p, r = inputs()
        i, j = np.indices(a.shape)
        k = (i > 2) & (j < 35)
        row = {"i": i[k], "j": j[k], "lead": 6, "pop": p[k], "rate": r[k]}
        row.update(
            {
                n: np.rint(x[k] * 100).astype("i2")
                for n, x in zip(tracked_score.CONTROLS, (c, a, b, c), strict=True)
            }
        )
        methods = tb.structures()
        issued = tracked_score.predict(row, methods)
        for n, method in enumerate(methods.values(), len(tracked_score.CONTROLS)):
            keep = (i[k] >= 9) & (j[k] < 27) & (i[k] < 20) & (j[k] > 6)
            expected = method.predict(6, a, b, c, p, r)
            np.testing.assert_array_equal(issued[n, keep], expected[k][keep])

    def test_reject_wrong_inputs(self) -> None:
        method = tb.structures()["area"]
        f = inputs()
        for h in (3, 13):
            with self.assertRaises(ValueError):
                method.predict(h, *f)
        with self.assertRaises(ValueError):
            method.predict(5, f[0][1:], *f[1:])
        with self.assertRaises(ValueError):
            replace(method, radius=6)
        with self.assertRaises(ValueError):
            replace(method, fade_to=method.fade_from)
        with self.assertRaises(ValueError):
            replace(method.restore, wet=-0.3)
