"""Development echo maps retain a trusted core and have a finite wet perimeter."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import (
    cell_trial,
    storm_cells,
    storm_layers,
    storm_refresh,
    storm_synthesis,
)


class Cells(unittest.TestCase):
    def test_forecast_bounds_and_protected_cores(self) -> None:
        rng = np.random.default_rng(39142)
        shape = (60, 58)
        y, x = np.indices(shape)
        support = x + y > 14
        wx = np.zeros((*shape, 5), "f")
        wx[..., 0] = 0.12
        wx[..., 1] = 0.018
        wx[..., 3] = 68
        wind = np.ones((*shape, 2), "f")
        noise = rng.standard_normal(shape, dtype=np.float32)
        air = np.zeros((*shape, 4), "f")
        coverage = np.broadcast_to(
            np.array([0.43, 0.215, 0.06, 0.02, 0.66, 0.39, 0.10, 0.03], "f"),
            (*shape, 8),
        ).copy()
        coverage[~support] = 0
        old = np.where(support, rng.uniform(0, 55, (4, *shape)), -32).astype("f")
        state = storm_synthesis.State.compute(
            support, wx, noise, old[2], coverage, air, wind
        )
        for member in [
            *storm_cells.designs().values(),
            *storm_layers.designs().values(),
            *storm_refresh.designs().values(),
        ]:
            experiment = member.predict(state, 37, old[:3], old[3])
            if isinstance(member, storm_refresh.Margin):
                single = storm_synthesis.State.compute(
                    support, wx, noise, old[0], coverage, air, wind
                )
                np.testing.assert_array_equal(
                    experiment, member.apply(single, 37, old[0])
                )
            reference = old[member.anchor]
            threshold = 20 if member.edge else 35
            self.assertTrue(np.isfinite(experiment).all())
            self.assertTrue((experiment[~support] == -32).all())
            self.assertTrue(np.all((experiment == -32) | (experiment >= 5)))
            np.testing.assert_array_equal(
                experiment >= threshold, reference >= threshold
            )
            np.testing.assert_array_equal(
                experiment[experiment >= threshold], reference[reference >= threshold]
            )
            with self.assertRaises(ValueError):
                member.predict(state, 12, old[:3], old[3])

    def test_common_hits_exclude_missing_observations(self) -> None:
        before = np.array([[[20, 40, 50, 15, 20, 36]], [[25, 35, 35, 35, 5, 5]]], "f")
        after = np.array([[[20, 10, 30, 15, 2, 20]], [[10, 35, 34, 18, 32, 9]]], "f")
        truth = np.array(
            [[[21, 22, np.nan, 21, 5, 33]], [[12, 21, 40, 10, 15, np.nan]]], "f"
        )
        result = cell_trial.details(before, after, truth)["detail"]
        at20 = result[:, cell_trial.EXTRA.index(20)]
        np.testing.assert_array_equal(at20[1, :9], [1, 2, 1, 1, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(at20[0, :9], [1, 1, 0, 1, 1, 1, 1, 0, 0])
