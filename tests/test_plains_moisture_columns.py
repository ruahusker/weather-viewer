"""Private late map pressure packing, geography and moisture fallbacks."""

import unittest

import numpy as np
import torch

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import column_change as flow
from scripts.fart_moisture import dry_wake, spatial_net
from scripts.fart_moisture import field_national as national
from scripts.fart_moisture import spatial_air as air


class AirColumns(unittest.TestCase):
    def setUp(self) -> None:
        n = 59
        z = np.zeros((n, n), "f")
        w = z + 1 / 15000.0
        self.g = Geometry(w, z, z, -w, z, z, np.ones_like(z, bool))
        self.x = np.zeros((n, n, 31), "f")
        self.x[..., :6] = [996.6, 18.0, 14.0, 1.0, 0.0, 165.0]
        for i, h in enumerate(air.HEIGHTS):
            self.x[..., 6 + i * 5 : 11 + i * 5] = [
                10.0 - 5 * i,
                10.0 - 5 * i,
                0.0,
                0.0,
                h,
            ]

    def test_saturation_and_drying(self) -> None:
        a = flow.moist(self.g, self.x, self.x)
        np.testing.assert_allclose(a[..., :3], 1.0, atol=1e-5)
        np.testing.assert_allclose(a[..., 3:9], 0.0, atol=1e-6)
        dry = self.x.copy()
        dry[..., 7::5] -= 5
        b = flow.moist(self.g, self.x, dry)
        self.assertTrue(np.all(b[..., 3] > 0.0))
        self.assertLess(np.max(b[..., 4]), 0.0)
        self.assertLess(np.max(b[..., 5]), 0.0)
        np.testing.assert_allclose(b[..., 6], 0.0, atol=1e-6)
        self.assertTrue(np.all(b[..., 9] == 1.0))

    def test_exclude_terrain_and_missing_levels(self) -> None:
        self.x[..., 0] = 750.0
        self.x[..., 5] = 1750.0
        a = flow.moist(self.g, self.x, self.x)
        self.x[..., 6:16] = np.nan
        np.testing.assert_array_equal(flow.moist(self.g, self.x, self.x), a)
        self.assertAlmostEqual(float(a[20, 20, 9]), 300.0 / 525.0, places=6)
        self.x[..., 0] = 420.0
        self.x[..., 5] = 6900.0
        z = flow.moist(self.g, self.x, self.x)
        projected = dry_wake.layer(z, Interpolation(self.g.mask, (290, 290), 2))
        self.assertTrue((projected == 0.0).all())

    def test_packing_and_geometry(self) -> None:
        q = national.packed(self.x)
        self.assertLess(np.max(abs(q[..., 0] - self.x[..., 0])), 0.04)
        lon = np.full(self.g.mask.shape, -97.1, "f")
        weather = np.zeros((*lon.shape, 14), "f")
        weather[..., 0] = 0.22
        weather[..., 2] = 0.04
        weather[..., 11] = -0.3
        args = national.inputs(self.g, lon, (q, q, q), weather, 491520, 48)
        self.assertEqual(args[0].shape, (1, air.PROFILE_COUNT, 85, 85))
        self.assertTrue((args[0][:, :, :13] == 0.0).all())
        padded = spatial_net.EchoField("field_path").eval()
        with torch.inference_mode():
            all_logits = padded(*args)
            part = padded(
                args[0][:, :, 4:55, 6:57],
                args[1][:, :, 4:29, 6:31],
                args[2][:, :, 4:29, 6:31],
            )
        torch.testing.assert_close(
            part, all_logits[:, :, 4:29, 6:31], atol=5e-6, rtol=1e-5
        )

    def test_development_recipes_keep_dry_cells_and_bounds(self) -> None:
        geometry = self.g.mask.copy()
        geometry[:3] = False
        z = np.random.default_rng(552).normal(size=geometry.shape).astype("f")
        wx = np.zeros((*z.shape, 5), "f")
        state = dry_wake.distribution.Structure.prepare(geometry, z, z * 0 - 32.0, wx)
        p = np.zeros((*z.shape, 8), "f")
        signals = np.ones((*z.shape, 4), "f")
        for name, method in dry_wake.designs().items():
            with self.subTest(name=name):
                dry = method.predict(state, p, signals)
                self.assertTrue((dry == -32).all())
                wet = method.predict(
                    state,
                    p + np.array([0.6, 0.4, 0.12, 0.03, 0.9, 0.65, 0.22, 0.05], "f"),
                    signals,
                )
                self.assertTrue(np.all(wet[~geometry] == -32))
                self.assertTrue((wet >= 20.0).any())
                self.assertTrue(np.isfinite(wet).all())
                self.assertLessEqual(wet.max(), 30.0)


if __name__ == "__main__":
    unittest.main()
