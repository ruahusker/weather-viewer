"""Map interpolation and parcel calculations must match point-style layouts."""

import unittest
from unittest.mock import patch

import numpy as np

from pipeline.plains import columns, parcels


def fixtures(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(381)
    ground = rng.normal(size=(size, 6)).astype("f")
    # Include ties at and just to either side of the pressure anchors,
    # low valleys, tall mountains and a narrow tail block.
    shifts = np.array([-0.01, 0, 0.01], dtype="f")
    edges = (columns.PRESSURES[:15, None] + shifts).ravel()
    ground[:, 0] = np.resize(np.r_[edges, np.array([1120, 1045, 566], dtype="f")], size)
    ground[:, 1] = rng.uniform(-38, 39, size)
    ground[:, 2] = ground[:, 1] - rng.uniform(0, 23, size)
    ground[:, 5] = rng.uniform(-20, 3000, size)
    aloft = rng.normal(size=(size, 8, 5)).astype("f")
    aloft[..., 0] = ground[:, 1:2] - np.array([0, 5, 15, 26, 34, 48, 53, 59])
    aloft[..., 1] = aloft[..., 0] - rng.uniform(-3, 40, size=(size, 8))
    aloft[..., 4] = np.array([750, 1510, 3120, 5520, 7200, 9040, 10380, 11765])
    corr = rng.normal(size=(size, len(columns.MIDDLE), 4)).astype("f")
    return ground, aloft, corr


def regular(g: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, ramp = columns.linear(g, a)
    x[:, columns.MIDDLE, :4] += y * ramp[..., None]
    x[..., 1] = np.minimum(x[..., 1], x[..., 0])
    return x


class BlockTests(unittest.TestCase):
    def test_same_as_full_log_interpolation_and_immutable_inputs(self) -> None:
        for n in [1, 19, 512, 8192, 8193]:
            with self.subTest(cells=n):
                g, a, y = fixtures(n)
                for x in (g, a, y):
                    x.flags.writeable = False
                out = columns._block_profile(g, a, y)
                self.assertTrue(np.array_equal(regular(g, a, y), out, equal_nan=True))
                self.assertTrue(
                    (np.isnan(out[..., 0]) == (columns.PRESSURES >= g[:, :1])).all()
                )
                self.assertEqual(out.strides[0], out.itemsize)

    def test_neural_output_uses_map_and_point_paths(self) -> None:
        for n in (511, 512, 2789):
            g, a, y = fixtures(n)
            with patch.object(columns.Interpolator, "estimate", return_value=y):
                model = object.__new__(columns.Interpolator)
                values = model.profile(g, a, np.full(n, 484250))
            self.assertTrue(np.array_equal(regular(g, a, y), values, equal_nan=True))

    def test_mixed_layer_matches_original_contiguous_layout(self) -> None:
        p = columns.PRESSURES
        g, a, y = fixtures(1031)
        # The operational domain has a valid 700 to 500 mb downdraft origin.
        g[:, 0] = g[:, 0].clip(610, 1060)
        x = np.ascontiguousarray(regular(g, a, y))
        mixed, unstable, down = parcels.starters(g, x)
        p0 = g[:, :1]
        first = np.argmax(p < p0 - 100, axis=1)
        top = x[np.arange(len(g)), first, :2]
        weight = np.log(p0 / p) / np.log(p0 / p[first, None])
        start = mixed[:, None, 1:3] - parcels.K
        sub = start + weight[..., None] * (top[:, None] - start)
        ml = parcels.lift(
            *mixed.T, np.where((p >= p0 - 100)[..., None], sub, x[:, :, :2])
        )
        mu = parcels.lift(*unstable.T, x)
        result = parcels.extended(g, columns._block_profile(g, a, y))
        for source, prefix in [(ml, "ml"), (mu, "mu")]:
            for variable in ("cape", "cin"):
                np.testing.assert_array_equal(
                    result[prefix + variable], source[variable]
                )
        np.testing.assert_array_equal(result["dcape"], parcels.downward(g, x, down))
