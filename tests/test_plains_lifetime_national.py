"""Independent checks of the private F13–60 map and feature diagnostics."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import (
    continuity,
    edits,
    lifecycle,
    national,
    organization,
    render,
)


class LifetimeDiagnostic(unittest.TestCase):
    def test_hybrid_uses_distinct_sources_for_growth_and_survival(self) -> None:
        class Fixed:
            def __init__(self, value: int) -> None:
                self.value = value

            def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                return torch.full((len(x), 8), self.value, dtype=torch.float32), None

        hybrid = lifecycle.Hybrid(Fixed(3), Fixed(-1))
        data, _ = hybrid(torch.ones((3, 5)))
        np.testing.assert_array_equal(
            data.numpy(), [[-1, -1, -1, -1, 3, -1, -1, 3]] * 3
        )
        empty = np.zeros((12, 12), "f")
        frame = render.Frame(
            empty + CLEAR_DBZ,
            empty == 0,
            empty,
            empty,
            empty,
            empty,
            empty + 0.178,
            empty,
            empty,
            empty,
        )
        z = np.zeros((12, 12, 8), "f")
        z[..., 2] = z[..., 5] = 0.038
        z[..., 3] = z[..., 6] = 0.178
        z[..., 4] = z[..., 7] = 0.595
        state = lifecycle.hybrid_state(frame, z)
        np.testing.assert_allclose(state.initiation, 0, atol=1e-5)
        np.testing.assert_allclose(state.duration, 0, atol=1e-5)
        z[..., 4] = z[..., 7] = 0.25
        clearing = lifecycle.hybrid_state(frame, z)
        np.testing.assert_array_equal(clearing.initiation, state.initiation)
        self.assertTrue((clearing.duration < -0.95).all())
        z[..., 2] = z[..., 5] = 0.2
        developing = lifecycle.hybrid_state(frame, z)
        self.assertTrue((developing.initiation > 0.7).all())
        np.testing.assert_array_equal(developing.duration, clearing.duration)
        with self.assertRaises(ValueError):
            lifecycle.hybrid_state(frame, z[1:])

    def test_neighbors_do_not_treat_unknown_as_clear_or_split_echoes(self) -> None:
        active = np.zeros((40, 40), bool)
        valid = ~active
        active[8:11, 8:11] = True
        active[25, 25] = True
        counts = organization.sums(active, valid)
        np.testing.assert_array_equal(counts[:8], [10, 1600, 2, 1, 10, 10, 24, 40])
        valid[25, 26] = False
        counts = organization.sums(active, valid)
        np.testing.assert_array_equal(counts[:8], [10, 1599, 1, 0, 9, 9, 24, 39])
        valid[9, 9] = False
        counts = organization.sums(active, valid)
        np.testing.assert_array_equal(counts[:8], [9, 1598, 0, 0, 0, 0, 16, 31])
        with self.assertRaises(ValueError):
            organization.sums(active, valid[1:])

    def test_displaced_common_wake_ignores_missing_upstream(self) -> None:
        valid = np.ones((12, 12), bool)
        a = np.zeros((2, 12, 12), "f")
        a[:, 4:8, 3:7] = 21
        y, x = np.indices(valid.shape, dtype="f")
        b = np.roll(a, 2, axis=2)
        b[1, 4:8, 3:5] = 21
        raw = continuity.count(a, b, valid, x - 2, y)
        np.testing.assert_array_equal(raw[1, 0], [16, 16, 8, 8, 0, 8, 8])
        np.testing.assert_array_equal(raw[1, 1], [24, 16, 16, 8, 8, 8, 8])
        valid[:, 1:3] = False
        blocked = continuity.count(a, b, valid, x - 2, y)
        np.testing.assert_array_equal(blocked[:, :, 3:5], 0)
        self.assertFalse(blocked[2].any())

    def test_bound_only_affects_unsupported_texture_peaks(self) -> None:
        zero = np.zeros((32, 32), "f")
        domain = np.ones_like(zero, bool)
        base = zero + CLEAR_DBZ
        frame = render.Frame(
            base,
            domain,
            zero,
            zero + 2,
            zero + 0.15,
            zero,
            zero + 0.12,
            zero,
            zero,
            zero,
        )
        old, new = [lifecycle.options()[k] for k in ("small", "bound")]

        def simulate(rule: lifecycle.Rule, data: render.Frame) -> np.ndarray:
            return rule.apply(lifecycle.State(data, zero, zero), 48)

        self.assertLess(simulate(new, frame).mean(), simulate(old, frame).mean())
        for data in (
            replace(frame, probability=zero + 0.31),
            replace(frame, texture=zero + 0.9),
        ):
            np.testing.assert_array_equal(simulate(new, data), simulate(old, data))
        with self.assertRaises(ValueError):
            replace(new, restraint=1.5)
        with self.assertRaises(ValueError):
            replace(new, organization=1.0)

    def test_signed_native_values_at_edges(self) -> None:
        valid = np.ones((3, 3), bool)
        valid[0, 1] = False
        g = Interpolation(valid, (15, 15), 2)
        centers = np.arange(len(edits.WEATHER), dtype="f") - 7.25
        raw = np.broadcast_to(centers, (3, 3, len(centers))).copy()
        raw[~valid] = np.nan
        z = np.stack(edits.signed_fields(raw, g), -1)
        self.assertEqual(z.shape, (15, 15, len(centers)))
        keep = g.den > 1e-5
        np.testing.assert_allclose(
            z[keep], np.broadcast_to(centers, z[keep].shape), atol=2e-6
        )
        np.testing.assert_array_equal(z[~keep], 0)
        with self.assertRaises(ValueError):
            edits.signed_fields(raw[..., :-1], g)

    def test_turnover_weakens_old_cells_without_filling_clear_air(self) -> None:
        zero = np.zeros((40, 40), "f")
        domain = np.ones_like(zero, bool)
        base = zero + CLEAR_DBZ
        base[6:34, 6:34] = 22
        base[16:24, 16:24] = 41
        frame = render.Frame(
            base,
            domain,
            np.maximum(0, base),
            zero - 1,
            zero,
            zero,
            zero + 0.18,
            zero,
            zero,
            zero,
        )
        rule = lifecycle.options()["turnoff"]
        stable = rule.apply(lifecycle.State(frame, zero - 1, zero), 48)
        rapid = rule.apply(lifecycle.State(frame, zero + 1, zero), 48)
        self.assertLess(rapid[10, 10], stable[10, 10])
        for item in (stable, rapid):
            np.testing.assert_array_equal(item[base == CLEAR_DBZ], CLEAR_DBZ)
            np.testing.assert_array_equal(item[base == 41], 41)
        with self.assertRaises(ValueError):
            replace(rule, turnover=-1)

    def test_scanlines_do_not_wrap_or_count_mask_edge(self) -> None:
        f = np.ones((6, 12), bool)
        self.assertEqual(national.length(f), 12)
        self.assertEqual(national.length(~f), 0)
        valid = f.copy()
        f[3:] = False
        self.assertEqual(national.edges(f, valid), [12])
        self.assertEqual(national.edges(f.T, valid.T), [0])
        valid[3, 5] = False
        self.assertEqual(national.edges(~f, valid), [6])
        self.assertEqual(national.edges(f, f), [0])

    def test_packed_handoff_cores_and_hourly_changes(self) -> None:
        valid = np.ones((4, 5), bool)
        valid[0, 0] = False
        base = np.full(valid.shape, CLEAR_DBZ, "f")
        base[2, 2:5] = [20, 34.99, 35]
        wet = base.copy()
        wet[2, 2] = 19.98
        wet[1, 1] = 23.482

        def raster(values: np.ndarray, fill: float) -> np.ndarray:
            out = np.full(valid.shape, fill, "f")
            out[valid] = values
            return out

        with patch.object(national, "raster", raster):
            for h in (13, 14, 15):
                with self.assertRaisesRegex(ValueError, "handoff"):
                    national.encode(base, wet, valid, h)
                pair, _ = national.encode(base, base.copy(), valid, h)
                np.testing.assert_array_equal(pair[0], pair[1])
            _, output = national.encode(base, wet, valid, 24)
            self.assertAlmostEqual(output[1, 1], 23.48, places=5)
            changes = national.measures(output, base, valid)
            self.assertEqual(changes["20"]["new"], 1)
            self.assertEqual(changes["20"]["gone"], 1)
            self.assertEqual(changes["35"]["overlap"], 1)
            wet[2, 4] = 35.01
            with self.assertRaises(ValueError):
                national.encode(base, wet, valid, 24)
