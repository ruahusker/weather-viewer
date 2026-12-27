"""Tests of transport sign, domain edges and strong core preservation."""

import unittest
from types import SimpleNamespace

import numpy as np

from scripts.fart_moisture.storm_edge import Edge, environment, rules


class EdgeTests(unittest.TestCase):
    @staticmethod
    def setup(direction: float = 1.0) -> Edge:
        mask = np.ones((64, 64), bool)
        mask[:5, :] = False
        forcing = np.zeros(mask.shape, "f")
        air = np.zeros((*mask.shape, 4), "f")
        cover = np.zeros((*mask.shape, 8), "f")
        cover[:, 18:46, 1] = 0.3
        state = SimpleNamespace(forcing=forcing, support=mask, air=air, cover=cover)
        p = np.full((*mask.shape, 3), 0.2, "f")
        wind = np.zeros((*mask.shape, 2), "f")
        wind[..., 0] = 9.0 * direction
        control = np.full(mask.shape, 19.0, "f")
        control[26:32, 29:35] = 38.0
        trial = np.full_like(control, 24.0)
        trial[47:53, 48:57] = 55.0
        return Edge.create(control, control, trial, state, p, wind)

    def test_upwind_is_wetter_at_eastern_leading_edge(self) -> None:
        c = self.setup()
        self.assertGreater(c.displacement[30, 46], 0.3)
        self.assertLess(c.displacement[30, 18], -0.3)
        reversed_flow = self.setup(-1.0)
        np.testing.assert_allclose(
            reversed_flow.displacement, -c.displacement, atol=1e-6
        )
        self.assertGreater(c.drying[30, 18], c.drying[30, 46])
        self.assertGreater(
            rules()["front"].predict(c)[30, 46], rules()["front"].predict(c)[30, 18]
        )

    def test_domain_boundary_has_no_dry_donor(self) -> None:
        c = self.setup()
        self.assertFalse(np.any(c.displacement[:, :4]))
        x = environment(c.support, np.ones_like(c.core), 6.0)
        np.testing.assert_allclose(x[c.support], 1.0, atol=1e-5)
        np.testing.assert_array_equal(x[~c.support], 0.0)

    def test_no_new_or_weakened_strong_cores(self) -> None:
        c = self.setup()
        for method in rules().values():
            y = method.predict(c)
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(np.all(y[~c.support] < 5))
            for k in (35.0, 45.0):
                np.testing.assert_array_equal(y >= k, c.core >= k)
                np.testing.assert_array_equal(y[c.core >= k], c.core[c.core >= k])

    def test_no_rain_out_of_a_dry_forecast(self) -> None:
        c = self.setup()
        for f in (c.trial, c.core, c.sound):
            f.fill(0.0)
        for method in rules().values():
            self.assertTrue(np.all(method.predict(c) < 5.0))


if __name__ == "__main__":
    unittest.main()
