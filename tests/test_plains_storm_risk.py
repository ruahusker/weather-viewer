"""Check temporal isolation, measured support and conditional edit decisions."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.fart_unified import (
    arrays,
    atmosphere,
    choices,
    crossfit,
    daily,
    forecast,
    network,
    risk,
    risk_maps,
    risk_scores,
    trio,
    trio_driver,
)


def samples() -> tuple:
    t = crossfit.boundary(2025) + 55
    base = np.zeros((3, 128, 128), "f")
    base[:, 40:80, 40:80] = 25.0
    base[1, 47, 48] = 36.0
    base[1, 53, 55] = 39.0
    m = base.copy()
    m[1:, 10:20, 10:20] = 23.0
    m[1:, 42:45, 60:65] = 16.0
    mask = np.ones_like(base, bool)
    mask[:, :, :3] = False
    p = np.zeros((3, 32, 32, len(forecast.NAMES)), "f2")
    p[..., :4] = [0.45, 0.18, 0.06, 0.25]
    x = choices.Pair(t, np.array(["ABC"] * 3), np.array([13, 23, 37]), base, m, mask, p)
    wx = np.zeros((3, 32, 32, network.TOTAL), "f2")
    y = np.where(mask, base, np.nan)
    y[1:, 10:20, 10:14] = 21.0
    y[1:, 10:20, 15:20] = np.nan
    return x, wx, y


class RiskTest(unittest.TestCase):
    def test_support_counts(self) -> None:
        x, _, y = samples()
        z = risk.targets(y, x.b, x.m).sum((1, 2))
        np.testing.assert_array_equal(z[:, 2], [0, 40, 40])
        np.testing.assert_array_equal(z[:, 6], [0, 50, 50])
        np.testing.assert_array_equal(z[:, 7], [0, 15, 15])
        np.testing.assert_array_equal(z[:, 4], np.isfinite(y).sum((1, 2)))

    def test_correction_never_sees_verification_footprint(self) -> None:
        x, wx, y = samples()
        a = risk.features_for(wx, x.p, x.b, x.m, x.mask)
        y[:] = np.nan
        b = risk.features_for(wx, x.p, x.b, x.m, x.mask)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (3, 32, 32, risk.TOTAL))
        self.assertGreater(a[1, 4, 4, risk.CONTEXT + risk.CHOICES.index("add")], 0.99)
        self.assertTrue(np.isfinite(a).all())

    def test_rain_identity_and_off_switch(self) -> None:
        x, wx, _ = samples()
        a = risk.features_for(wx, x.p, x.b, x.m, x.mask)
        nets = {k: [risk.Risk(k).eval()] for k in risk.SOURCES}
        p = risk_maps.estimate(nets, a, "cpu")
        maps = risk_maps.maps(x, p)
        for name in ("maps", "weather", "rotated"):
            np.testing.assert_array_equal(maps[name], x.m)
        for m in maps.values():
            np.testing.assert_array_equal(m[x.b >= 35], x.b[x.b >= 35])
            np.testing.assert_array_equal(m[0], x.b[0])
        p[:, 0, 0, 0] += 0.1
        with self.assertRaises(ValueError):
            risk_maps.maps(x, p)

    def test_weather_control_ignores_both_forecasts(self) -> None:
        x = torch.randn(3, risk.TOTAL, 32, 32)
        x[:, 0] = 0.24
        a = risk.Risk("weather").eval()
        with torch.no_grad():
            a.correction[-1].weight.fill_(0.1)
            y = a(x)
            x[:, risk.CONTEXT :] += 4
            torch.testing.assert_close(a(x), y)
            torch.testing.assert_close(a(x, True), y)

    def test_rotation_moves_only_the_forecast_channels(self) -> None:
        x = torch.randn(2, risk.TOTAL, 16, 16)
        x[:, 0] = 0.25
        a = risk.Risk("maps").eval()
        with torch.no_grad():
            a.correction[-1].weight.fill_(0.1)
            p = a(x, True)
            self.assertGreater(float((p - a(x)).abs().sum()), 0)
            x[:, risk.CONTEXT :] = torch.flip(x[:, risk.CONTEXT :], (2, 3))
            torch.testing.assert_close(a(x), p)

    def test_no_missing_echo_penalty(self) -> None:
        pair, w, y = samples()
        y[0] = np.nan
        x = (
            torch.from_numpy(risk.features_for(w, pair.p, pair.b, pair.m, pair.mask))
            .float()
            .permute(0, 3, 1, 2)
        )
        v = (
            torch.from_numpy(risk.targets(y, pair.b, pair.m))
            .float()
            .permute(0, 3, 1, 2)
        )
        p = torch.full((3, 1, 32, 32), 0.28, requires_grad=True)
        loss = risk.objective(p, x, v)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(torch.count_nonzero(p.grad[0]), 0)
        self.assertGreater(torch.count_nonzero(p.grad[1:]), 0)
        self.assertFalse(risk.errors(p, v)[0].any())

    def test_sign_of_confidence_and_limits(self) -> None:
        old = np.array([0.20] * 5)
        p = np.array([0.20, 0.70, 0.07, 0.70, 0.07])
        gain = risk_maps.relative(p, old, np.array([1, 1, 1, 0, 0], bool))
        np.testing.assert_allclose(gain, [1, 1, 0.1, 0.1, 1])
        self.assertTrue(np.all((gain > 0) & (gain <= 1)))

    def test_validation_calculation(self) -> None:
        counts = np.ones((4, 4, 3))
        counts[:, :, 2] = 0.25
        test = counts.copy()
        test[:, 2, 2] *= 0.90
        h = np.array([16, 18, 36, 57])
        r = risk.selection(test, counts, h)
        self.assertAlmostEqual(r["loss"], -0.02)
        test[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            risk.selection(test, counts, h)

    def test_edit_scores_are_masked(self) -> None:
        x, _, y = samples()
        probs = np.repeat(x.p[..., 1][:, None], 4, axis=1)
        nums = risk_scores.scores(probs, x, y)
        np.testing.assert_array_equal(nums[1, 2, 0, :2], [50, 40])
        self.assertAlmostEqual(nums[1, 2, 0, 3], 40 * 0.82**2 + 10 * 0.18**2, places=2)
        r = risk_scores.report("development", np.full(3, x.t), x.h, nums)
        self.assertTrue(np.allclose(r["36-60"]["increase"]["relative_error"], 0))
        self.assertEqual(r["36-60"]["increase"]["count"], 50)
        self.assertEqual(r["48-60"]["increase"], {"count": 0})

    def test_role_and_alignment(self) -> None:
        x, w, _ = samples()
        d = arrays.Launch(x.t, x.s, x.h, w)
        np.testing.assert_array_equal(choices.aligned(d, x), w)
        with self.assertRaises(ValueError):
            choices.aligned(arrays.Launch(x.t + 1, x.s, x.h, w), x)
        changed = x.m.copy()
        changed[1, 47, 48] = 37.0
        with self.assertRaises(ValueError):
            x.validate(changed)

    def test_distant_mask(self) -> None:
        v = np.array([12 - 72, 13 - 72, 13, 42, 60, 60 + 72, 61 + 72])
        np.testing.assert_array_equal(
            daily.distant(v, np.array([0])),
            [True, False, False, False, False, False, True],
        )

    def test_equal_counts_on_identical_fields(self) -> None:
        x, _, y = samples()
        s, matched, edits = daily.measure(y[1], np.stack([x.b[1]] * 3))
        np.testing.assert_array_equal(s[0], s[2])
        np.testing.assert_array_equal(matched[:, 3], matched[:, 4])
        self.assertEqual(edits.sum(), 0)

    def test_endpoints_deduplicated_by_site_and_valid_hour(self) -> None:
        t = crossfit.boundary(2025) + 23
        s = trio.extend({t: [("ABC", 43), ("DEF", 14)], t + 4: [("ABC", 39)]})
        self.assertEqual(s[t], [("ABC", 41)])
        self.assertEqual(trio.requested(s), [("ABC", t + 41), ("ABC", t + 42)])
        with self.assertRaises(ValueError):
            trio.extend({t: [("ABC", 43), ("ABC", 44)]})
        with self.assertRaises(ValueError):
            trio.extend({crossfit.boundary(2026) - 33: [("ABC", 43)]})

    def test_triplet_requires_only_earlier_forcing(self) -> None:
        t = crossfit.boundary(2025) + 210
        a = np.zeros(0)
        d = atmosphere.Driver(t, np.array([0, 9, 12, 13, 14, 15]), a, a, a, a)
        np.testing.assert_array_equal(
            trio_driver.missing(d, [("ABC", 13)]), [7, 10, 11]
        )
        with self.assertRaises(ValueError):
            trio_driver.missing(d, [("ABC", 14)])


if __name__ == "__main__":
    unittest.main()
