"""Geographic and terrain checks on the late-hour echo experiment."""

import unittest

import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry
from scripts.fart_moisture import spatial_air as a


class SpatialFields(unittest.TestCase):
    def setUp(self) -> None:
        z = np.zeros((27, 29), "f")
        w = z + 1 / 15000.0
        self.geo = Geometry(w, z, z, -w, z, z, np.ones_like(z, bool))
        self.x = np.zeros((*z.shape, 31), "f")
        self.x[:, :, :6] = [1000, 18, 13, 8, 5, 160]
        for i, h in enumerate(a.HEIGHTS):
            self.x[..., 6 + 5 * i : 11 + 5 * i] = [5 - i, 3 - i, 0, 0, h]

    def test_no_influence_from_mountain_levels(self) -> None:
        self.x[..., 0] = 750
        self.x[..., 5] = 2100
        base, paths = a.fields(self.geo, self.x, self.x, self.x)
        self.x[..., 6:16] = np.nan
        test, other = a.fields(self.geo, self.x, self.x, self.x)
        np.testing.assert_array_equal(test, base)
        np.testing.assert_array_equal(paths, other)
        self.assertTrue(np.all(paths[..., : 2 * len(a.PARCEL)] == 0))
        self.assertTrue(np.all(paths[..., 2 * len(a.PARCEL)] == 1))

    def test_flow_follows_grid_and_rejects_empty_paths(self) -> None:
        y, x = np.indices(self.x.shape[:2])
        # Moving two grid cells east and one north in an hour. Along its path
        # the temperature is constant even though the local temperature falls.
        self.x[..., 8] = 30000.0 / (KNOT * 3600.0)
        self.x[..., 9] = 15000.0 / (KNOT * 3600.0)
        self.x[..., 6] = x + y
        new = self.x.copy()
        new[..., 6] -= 1
        _, v = a.fields(self.geo, self.x, self.x, new)
        self.assertEqual(v[10, 10, 0], 1)
        self.assertAlmostEqual(v[10, 10, 1], 0)
        self.assertEqual(v[10, 0, 0], 0)
        self.x[11, 8, 0] = 900.0
        _, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((v[10, 10, : len(a.PARCEL)] == 0).all())

    def test_saturation_approach_and_tendency(self) -> None:
        new = self.x.copy()
        new[..., 6] = 2
        new[..., 7] = 2
        profile, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((v[..., 1] == -1.5).all())
        self.assertTrue((v[..., 3] > 0).all())
        self.assertTrue((v[..., 4] > 0).all())
        self.assertTrue(np.isfinite(profile).all())
        self.geo.mask[:2, :] = False
        new[:2, :] = np.nan
        profile, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((profile[:2] == 0).all())
        self.assertTrue((v[:2] == 0).all())

    def test_does_not_use_buried_motion_or_estimated_display_layers(self) -> None:
        lon = self.x[..., 0] * 0 - 90
        mask = np.zeros_like(lon, bool)
        fine = self.x[..., :14].copy()
        x = a.point(fine, lon, 497000, 24, mask)
        fine[..., 7:12] = np.nan
        np.testing.assert_array_equal(x, a.point(fine, lon, 497000, 24, mask))


class SpatialNetwork(unittest.TestCase):
    def test_predicted_fields_tile_exactly_and_paths_ablate(self) -> None:
        import torch

        from scripts.fart_moisture.spatial_net import MODES, EchoField

        generator = torch.Generator().manual_seed(30)
        context = torch.rand(1, a.PROFILE_COUNT, 38, 41, generator=generator)
        local = torch.rand(1, len(a.LOCAL), 12, 15, generator=generator)
        path = torch.rand(1, a.DRIFT_COUNT, 12, 15, generator=generator)
        with torch.inference_mode():
            for mode in MODES:
                m = EchoField(mode).eval()
                full = m(context, local, path)
                sub = m(
                    context[:, :, 3:36, 2:38],
                    local[:, :, 3:10, 2:12],
                    path[:, :, 3:10, 2:12],
                )
                torch.testing.assert_close(
                    full[:, :, 3:10, 2:12], sub, rtol=1e-5, atol=2e-6
                )
                black = m(context, local, torch.zeros_like(path))
                self.assertEqual(torch.equal(full, black), mode in ("point", "field"))
                control = context.clone()
                control[:, :, : a.CONTEXT] = 100.0
                self.assertEqual(
                    torch.equal(full, m(control, local, path)),
                    mode in ("point", "path"),
                )

    def test_area_probabilities_respect_inclusion(self) -> None:
        import torch

        from scripts.fart_moisture.spatial_net import bounded

        z = torch.tensor([0.9, 0.75, 0.8, 0.1, 0.86, 0.5, 0.3, 0.6]).reshape(1, 8, 1, 1)
        torch.testing.assert_close(
            bounded(z).flatten(),
            torch.tensor([0.9, 0.75, 0.75, 0.1, 0.9, 0.75, 0.75, 0.3]),
        )

    def test_brier_equals_direct_cell_error(self) -> None:
        from scripts.fart_moisture.spatial_score import scores

        prob = np.array([0.8, 0.25, 0.1, 0.01, 0.9, 0.5, 0.2, 0.1])
        p = np.tile(prob, (1, 1, 2, 1))
        y = np.zeros_like(p)
        y[0, 0, 0] = [1, 8 / 21, 0, 0, 1, 1, 0, 0]
        counts = np.array([21, 25]).reshape(1, 1, 2, 1)
        score = scores(p, y.astype("f2"), counts)["cover20"]
        self.assertEqual(score[0], 46)
        self.assertAlmostEqual(score[1], 8 / 46)
        self.assertAlmostEqual(score[-1], (8 * 0.75**2 + 38 * 0.25**2) / 46)
        p[0, 0, 1, 2] = 1
        with self.assertRaisesRegex(ValueError, "Invalid echo probability"):
            scores(p, y, counts)
