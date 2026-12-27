"""Conservation, guidance, forecast timing and pairing in the moist precursor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_analysis import (
    moist,
    moist_compare,
    moist_issue,
    moist_learn,
    moist_tight,
)
from scripts.fart_analysis.calendar import issues


def torus(n: int = 6) -> moist.Domain:
    idx = np.arange(n * n, dtype="i4").reshape(n, n)
    nb = np.column_stack(
        [np.roll(idx, k, axis=j).ravel() for j in (1, 0) for k in (-1, 1)]
    )
    geo = np.tile(np.array([1, 1, 1e-4, 0], dtype="f"), (n * n, 1))
    rot = np.tile(np.array([1, 0, 0, -1], dtype="f"), (n * n, 1))
    return moist.Domain(nb, geo, rot, 12, np.ones((n, n), bool))


def atmosphere(size: int, unstable: bool = False) -> tuple:
    p = np.full(size, 750.0, dtype="f")
    x = np.zeros((size, 12, 4), dtype="f")
    x[:, :, 0] = 300 + np.arange(12) * (1.4 if unstable else 4.0)
    if unstable:
        x[:, :, 1] = 0.016 * np.exp(-np.arange(12) * 0.40)
    source = np.zeros((size, 2), dtype="f")
    return p, x, source


class Dynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        out = tempfile.TemporaryDirectory()
        cls.addClassCleanup(out.cleanup)
        cls.lib = moist.compile_model(Path(out.name))

    def setUp(self) -> None:
        self.domain = torus()
        self.dry = atmosphere(36)

    def solver(self, initial: tuple, workers: int = 2) -> moist.Solver:
        return moist.Solver(self.lib, self.domain, initial, workers, 18)

    def test_steady_dry_grid(self) -> None:
        state = self.solver(self.dry)
        before = state.state.copy()
        for j in range(3):
            d = moist.audit(state.advance(self.dry, self.dry, j))
            self.assertEqual(d["water_max_mm"], 0.0)
            self.assertEqual(d["maxima"]["rain"], 0.0)
            np.testing.assert_array_equal(before, state.state)
            np.testing.assert_array_equal(state.mass, self.dry[0])

    def test_threads_and_closed_faces(self) -> None:
        fields = atmosphere(36, True)
        fields[1][:, :, 2] = np.linspace(-6, 6, 36)[:, None]
        fields[1][:, :, 3] = np.sin(np.arange(36)[:, None]) * 4
        fields[2][:] = [304, 0.019]
        a, b = self.solver(fields, 1), self.solver(fields, 4)
        for j in range(3):
            v = a.advance(fields, fields, j)
            w = b.advance(fields, fields, j)
            np.testing.assert_array_equal(v, w)
            np.testing.assert_array_equal(a.state, b.state)
            np.testing.assert_array_equal(a.mass, b.mass)
            record = moist.audit(v)
            self.assertLess(record["water_max_mm"], 0.001)
            self.assertLess(abs(v[:, 6].sum(dtype="d")), 0.005)
            self.assertGreater(record["maxima"]["mean_lift"], 0.0)
            self.assertGreater(record["maxima"]["wind_change"], 0.0)
            self.assertGreaterEqual(np.min(a.state[..., 1:4]), 0.0)

    def test_plume_uses_surface_and_exchanges_water(self) -> None:
        m, x, no = atmosphere(36, True)
        results = []
        for s in (no, no + np.array([304, 0.019], "f")):
            fields = m, x, s
            solver = self.solver(fields)
            d = moist.audit(solver.advance(fields, fields, 0))
            results.append(d["means"])
            self.assertLess(d["water_max_mm"], 0.001)
        self.assertEqual(results[0]["plume_water"], 0)
        self.assertGreater(results[1]["plume_water"], 0)
        self.assertGreater(results[1]["rain"], results[0]["rain"])
        self.assertGreater(results[1]["latent"], 0)

    def test_evaporation_and_fallout(self) -> None:
        state = self.solver(self.dry)
        state.state[:, 0, 3] = 0.004
        rec = moist.audit(state.advance(self.dry, self.dry, 0))
        self.assertGreater(rec["means"]["rain"], 0.0)
        self.assertGreater(rec["means"]["evaporated"], 0.0)
        self.assertLess(rec["means"]["rain"], rec["means"]["initial"])
        self.assertLess(rec["water_max_mm"], 0.001)

    def test_unsafe_step_fails_closed(self) -> None:
        state = self.solver(self.dry, 4)
        state.state[0, :, 4] = 1000
        with self.assertRaises(ValueError):
            state.advance(self.dry, self.dry, 0)
        with self.assertRaises(ValueError):
            self.solver(self.dry).advance(self.dry, self.dry, 3)
        with self.assertRaises(ValueError):
            moist.Solver(self.lib, self.domain, self.dry, 2, 13)

    def test_audit_fails_closed(self) -> None:
        x = np.zeros((5, len(moist.OUTPUT)), "f")
        for col, value in ((0, -1.0), (8, 0.012), (10, 1.0), (3, np.nan)):
            bad = x.copy()
            bad[0, col] = value
            with self.assertRaises(ValueError):
                moist.audit(bad)


class Features(unittest.TestCase):
    def test_pressure_and_height_filter(self) -> None:
        state = np.zeros((2, 46), "f")
        state[:, :6] = [810, 15, 5, 8, 5, 2000]
        air = state[:, 6:].reshape(2, 8, 5)
        air[..., 4] = [720, 1480, 1940, 5700, 7600, 9050, 10100, 11400]
        air[..., 0] = np.arange(8) * -8
        air[..., 1] = air[..., 0] - 10
        air[..., 2] = 12
        air[1, :3, :4] = 90
        _, ref = moist.interpolate(state, torus().rotate[:2], 12)
        np.testing.assert_array_equal(ref[0], ref[1])
        state[1, 0] = 405
        with self.assertRaises(ValueError):
            moist.interpolate(state, torus().rotate[:2], 12)

    def test_missing_levels(self) -> None:
        surf = np.zeros((1, 2, 3, 14), dtype="f")
        surf[0, 0, 0, 10:12] = np.nan
        a = {
            "surface": surf,
            "layers": np.zeros((1, 2, 3, 20)),
            "prob": np.zeros((1, 2, 3, 3)),
            "bands": np.zeros((1, 3, 2, 3, 2)),
            "lead": np.array([48]),
        }
        b = moist_learn.base_fields(a)
        self.assertTrue(np.isfinite(b).all())
        np.testing.assert_array_equal(b[0, 0, 0, 9:12], 0)
        self.assertEqual(b[0, 0, 1, 9], 1)
        surf[..., 7] = 500
        surf[..., 9] = -17
        np.testing.assert_array_equal(b, moist_learn.base_fields(a))

    def test_limited_coverage_is_unknown(self) -> None:
        grid = np.full((128, 128), np.nan, "f")
        grid[64, 64] = 42
        self.assertFalse(moist_learn.aggregate(grid)[..., 2].any())
        grid[:, :] = 22
        a = moist_learn.aggregate(grid)
        np.testing.assert_array_equal(a[..., 0], 1.0)
        np.testing.assert_array_equal(a[..., 1], 0.0)

    def test_disjoint_folds(self) -> None:
        times = issues(2025)
        group = moist_learn.block(times)
        for k in range(3):
            val = times + 60
            tr, te = moist_learn.folds({"group": group, "valid": val}, k)
            self.assertFalse(set(times[tr] // 24) & set(times[te] // 24))
            val[tr[0]] = val[te[0]]
            with self.assertRaises(ValueError):
                moist_learn.folds({"group": group, "valid": val}, k)

    def test_grid_choice_uses_schedule_only(self) -> None:
        sites = {
            25: [("A", 13), ("A", 37)],
            26: [("A", 20), ("B", 22), ("C", 26)],
            49: [("A", 27)],
        }
        self.assertEqual(list(moist_tight.select(sites)), [25, 49])

    def test_fixed_area_shares_tied_ranks(self) -> None:
        a = np.array([[1.0, 2.0, 2.0], [0.0, 3.0, 1.0]])
        w = np.ones_like(a)
        w[0, 1] = 0.5
        w[1, 1] = 0
        result = moist_compare.strongest(a, w, frac=0.25)
        self.assertAlmostEqual(result.sum(), w.sum() * 0.25)
        self.assertEqual(result[1, 1], 0.0)
        self.assertAlmostEqual(result[0, 2], result[0, 1] * 2)
        np.testing.assert_allclose(moist_compare.strongest(a * 0, w), 0.05 * w)

    def test_direct_support(self) -> None:
        v = np.zeros((2, 25, 25, 11), dtype="f")
        v[..., -1] = 1
        v[0, 0, :, -1] = 0.5
        v[1, -1, :, -1] = 0
        p = np.zeros((25, 25, 2, 2), dtype="f")
        p[..., 0, :] = 0.5
        labels = np.ones((25, 25, 3), dtype="f")
        o = moist_compare.direct(v, p, np.ones((25, 25), bool), labels)
        self.assertEqual(o["valid"], 23 * 25)
        np.testing.assert_allclose(o["hits"], 23 * 25 * 0.05)
        np.testing.assert_allclose(o["mse"][:, 0], [23 * 25 * 0.25, 23 * 25])

    def test_guidance_precedes_sampling(self) -> None:
        raw = np.full((3, 3, 14), 0.01, "f")
        p = np.full((3, 3, 2), 0.3, "f")
        p[0, 0] = 0
        mask = np.ones((3, 3), bool)
        mask[2, 2] = False
        before = raw.copy()
        x = moist_issue.adjust(raw, p, mask)
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(x[..., 2:], before[..., 2:])
        np.testing.assert_array_equal(x[2, 2, :2], 0)
        self.assertLess(x[0, 0, 0], before[0, 0, 0])
        self.assertGreater(x[1, 1, 0], before[1, 1, 0])
        self.assertGreater(x[1, 1, 1], before[1, 1, 1])


class GeneratorResponse(unittest.TestCase):
    def test_smooth_correction_bounds(self) -> None:
        from scripts.fart_analysis import moist_response as response

        x = np.random.default_rng(12).uniform(0, 1, (5, 5, 14)).astype("f")
        x[0, 0, 0] = 0
        x[1, 0, 0] = 1
        for delta in (-1.0, 0.0, 1.0):
            a = response.adjust(x, np.full((5, 5), delta, "f"))
            np.testing.assert_allclose(
                a[..., 1] / np.maximum(0.12, a[..., 0]),
                x[..., 1] / np.maximum(0.12, x[..., 0]),
                rtol=2e-7,
            )
            np.testing.assert_array_equal(a[..., 2:], x[..., 2:])
            self.assertEqual(a[0, 0, 0], 0)
            self.assertEqual(a[1, 0, 0], 1)
            self.assertTrue(np.all((a[..., 0] >= 0) & (a[..., 0] <= 1)))
        with self.assertRaises(ValueError):
            response.adjust(x, np.full((5, 5), np.inf))
        np.testing.assert_array_equal(
            response.scale(np.array([13, 14, 15, 18, 21, 60])), [0, 0, 0, 0.5, 1, 1]
        )

    def test_differentiable_spread_matches_inference(self) -> None:
        import torch

        from scripts.fart_analysis import moist_apply
        from scripts.fart_analysis import moist_response as response

        rng = np.random.default_rng(59)
        mask = rng.uniform(size=(25, 25)) > 0.3
        z = rng.uniform(-1, 1, size=(25, 25, 2)).astype("f")
        w = torch.from_numpy(response.optical_weights())
        result = response.spread(
            torch.from_numpy(z[None, ..., 0][:, None]),
            w,
            torch.from_numpy(mask.astype("f"))[None, None],
        )
        np.testing.assert_allclose(
            result[0, 0].numpy(), moist_apply.expand(z, mask)[..., 0], atol=5e-7
        )

    def test_mask_normalization_preserves_constants(self) -> None:
        from scripts.fart_analysis import moist_apply

        mask = np.zeros((25, 25), bool)
        mask[11, 12] = True
        y = moist_apply.expand(np.ones((25, 25, 2), "f"), mask)
        self.assertTrue(((y == 0) | (y == 1)).all())
        self.assertTrue(y.any())

    def test_gradient_channels_match_inference_and_stay_finite(self) -> None:
        import torch

        from pipeline.plains import refl_gen as gen
        from scripts.fart_analysis import moist_response as response
        from scripts.fart_moisture import replay

        rng = np.random.default_rng(28)
        x = rng.uniform(0, 0.6, (3, 16, 16, 14)).astype("f")
        x[..., 1] *= 0.06
        x[..., 2] *= 0.05
        x[..., 10] *= 170
        x[0, :4, :4, 10:12] = np.nan
        u = rng.uniform(-0.2, 0.2, (3, 16, 16)).astype("f")
        gain = torch.tensor(u[:, None], requires_grad=True)
        cond, mask = response.torch_channels(
            torch.from_numpy(x).permute(0, 3, 1, 2), gain
        )
        for j, fields in enumerate(response.adjust(x, u)):
            prior = gen.smooth_prior_from_env(*np.moveaxis(fields[..., :3], -1, 0))
            c, s = replay.channel(fields, 36, prior)
            np.testing.assert_allclose(cond[j].detach().numpy(), c, atol=1.0e-5)
            np.testing.assert_allclose(mask[j].detach().numpy(), s, atol=1.0e-5)
        (cond.sum() + mask.sum()).backward()
        self.assertTrue(torch.isfinite(gain.grad).all())
        self.assertGreater(float(gain.grad.abs().sum()), 0.0)

    def test_loss_ignores_unobserved_cells_and_rewards_clearing(self) -> None:
        import torch

        from scripts.fart_analysis import moist_response as response

        observed = torch.full((3, 1, 128, 128), -100.0)
        orig = torch.full_like(observed, 23.0)
        gain = torch.zeros_like(observed)
        self.assertEqual(float(response.loss(orig + 8, gain, observed, orig)), 0.0)
        observed[0] = 23
        observed[1:] = -32
        cleared = orig.clone()
        # A full-tile change triggers the explicit area-change penalty.
        # A local exit is rewarded when the observation also clears.
        cleared[1:, :, 40:52, 30:42] = 7
        self.assertLess(float(response.loss(cleared, gain, observed, orig)), 0.0)
        observed[1:] = 23.0
        self.assertGreater(float(response.loss(cleared, gain, observed, orig)), 0.0)
