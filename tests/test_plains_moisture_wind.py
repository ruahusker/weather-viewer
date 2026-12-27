"""Reference rotations and exclusion of calm or missing reports."""

import unittest

import numpy as np

from scripts.fart_moisture import wind_fit as fit
from scripts.fart_moisture import wind_frame as frame


class DirectionTest(unittest.TestCase):
    def test_correct_short_way_and_speed(self) -> None:
        a = np.deg2rad([359, 2, 90, 180, 45])
        b = np.deg2rad([1, 358, 270, 90, 86])
        v = np.stack([np.cos(a), np.sin(a)], 1) * 9
        w = np.stack([np.cos(b), np.sin(b)], 1) * 9
        angle = frame.error(v, w)
        np.testing.assert_allclose(np.abs(np.rad2deg(angle)), [2, 4, 180, 90, 41])
        np.testing.assert_allclose(frame.rotate(v, angle), w, atol=1e-10)
        q = frame.rotate(v, angle.clip(-fit.LIMIT, fit.LIMIT))
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 9)

    def test_angle_conditional_vector_full(self) -> None:
        v = np.array([[[8.0, 0], [8.0, 0], [8.0, 0], [0.0, 0], [8.0, 0]]])
        w = np.array([[[5.0, 0], [0.0, 6], [np.nan, 0], [0.0, 9], [0.0, 2]]])
        z = np.zeros((1, 5))
        r = fit.totals(v, w, z, z + 0.4)[0]
        np.testing.assert_array_equal(r[[0, 2, 4, 9]], [2, 1, 4, 1])
        self.assertAlmostEqual(r[1], 90.0)
        self.assertAlmostEqual(r[5], 3 + 10 + 9 + np.hypot(8, 2))
        self.assertAlmostEqual(r[7], 0.52)
        self.assertEqual(fit.totals(v, w, z, z, 15.0).sum(), 0.0)

    def test_pressure_direction_and_no_dependence_on_future_rows(self) -> None:
        lon, lat = np.meshgrid(np.linspace(-100, -92, 11), np.linspace(32, 39, 11))
        coords = np.stack([lon.ravel(), lat.ravel(), np.full(lon.size, 400.0)], 1)
        f = frame.Frame.build(coords)
        data = (
            np.broadcast_to([62, 53, 8, 0, 9, 12, 10], (2, 3, lon.size, 7))
            .astype("f")
            .copy()
        )
        data[..., 6] = lon.ravel() + 100
        h = np.array([24, 36])
        t = np.array([420000, 420012])
        x, names = f.features(data, h, t)
        # A positive pressure gradient to the east gives a northward
        # geostrophic component, to the left of eastward flow.
        self.assertGreater(x[0, 60, names.index("near_balanced_left")], 0.8)
        data[1] += 18
        y, _ = f.features(data, h, t)
        np.testing.assert_array_equal(x[0], y[0])
        with self.assertRaises(ValueError):
            f.features(data, h + 48, t)

    def test_circular_fit_capped_and_missing_omitted(self) -> None:
        names = [
            "lead",
            "direction_east",
            "previous_along",
            "near_balanced_along",
            "weak_previous_left",
        ]
        m = fit.Fit.blank(names)
        n = 100
        a = np.ones((n, 5))
        target = np.full(n, np.pi / 3)
        target[:5] = np.nan
        m.add(a, target)
        turn, p = fit.predictions(a, m.solve("regime", 0.2))
        self.assertEqual(m.rows, 95)
        np.testing.assert_allclose(turn, fit.LIMIT)
        np.testing.assert_array_equal(p, 0.0)
        with self.assertRaises(ValueError):
            m.solve("regime", 0.0)
