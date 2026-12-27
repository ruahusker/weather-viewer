"""Numerical and temporal guarantees for the trailing 24-hour precipitation chance."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains import wet_day as wet
from scripts.fart_moisture import rain_amount, rain_distribution

DECISION = Path(__file__).resolve().parents[1] / "docs/fart-water-lock-20261227.json"


class WetDay(unittest.TestCase):
    def test_pinned_calibration(self) -> None:
        import json

        model = wet.Probability.load(DECISION)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "other.json"
            bad.write_bytes(DECISION.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                wet.Probability.load(bad)
        policy = json.loads(DECISION.read_bytes())
        args = [
            np.array(policy["fit"][key], "f") for key in ("center", "scale", "weights")
        ]
        reference = rain_distribution.Calibration("simple", *args, policy["strength"])
        rng = np.random.default_rng(3490)
        for h in (24, 32, 42, 56, 60):
            p = rng.uniform(size=(137, 24)).astype("f") ** 6
            p[0] = 0
            p[1] = 1
            amount = p * 0.03
            summary = rain_distribution.gather(p, amount, h)
            target = reference.predict(summary)[0][:, 0]
            probability = model.raw(h, p.sum(1), p.max(1), amount.sum(1))
            np.testing.assert_allclose(probability, target, rtol=0, atol=5e-7)
            self.assertEqual(probability[0], 0.0)
            self.assertEqual(probability[1], 1.0)

    def test_auxiliary_is_the_frozen_predictor(self) -> None:
        rng = np.random.default_rng(248)
        fields = rng.uniform(size=(12, 512)).astype("f")
        p, t, f, a, tq, fq, e, u = fields[:8]
        t *= p
        f *= t
        fq *= tq
        copy = fields.copy()
        for h in (1, 17, 24, 42, 60):
            value = wet.water(h, p, t, f, tq, fq, u)
            check = rain_amount.ALTERNATIVES["mean"].predict(
                h, p, t, f, a, tq, fq, e, u
            )[0]
            np.testing.assert_allclose(value, check, rtol=2e-6, atol=1e-6)
        np.testing.assert_array_equal(copy, fields)
        with self.assertRaises(ValueError):
            wet.water(4, p, t, f, tq, fq, -u)
        with self.assertRaises(ValueError):
            wet.water(4, p, f, t, tq, fq, u)

    def test_window_wraps_at_hour_25_and_is_nested(self) -> None:
        model = wet.Probability.load(DECISION)
        size = 45
        with tempfile.TemporaryDirectory() as tmp:
            series = wet.Rolling(model, Path(tmp))
            rng = np.random.default_rng(810)
            p = rng.random((60, size), dtype="f") ** 9
            p[:, 0:3] = 0.0
            p[0, 0] = 0.97
            water = p * 0.03
            six = np.zeros_like(p)
            for k in range(5, 60):
                six[k] = p[k - 5 : k + 1].max(0) * 100
            six[6, 1] = 89.0
            for h in range(1, 61):
                fields = {}
                if h >= 6:
                    fields["pop_6h"] = six[h - 1].copy()
                if h >= 24:
                    fields["liquid_ge05"] = np.zeros(size, "f")
                    fields["liquid_ge05"][2] = 0.03
                out = series.append(h, p[h - 1], water[h - 1], fields)
                if h < 24:
                    self.assertIsNone(out)
                    continue
                a = p[h - 24 : h]
                raw = model.raw(h, a.sum(0), a.max(0), water[h - 24 : h].sum(0))
                bound = six[h - 19 : h].max(0)
                expected = np.maximum.reduce((raw * 100, bound, fields["liquid_ge05"]))
                np.testing.assert_allclose(out, expected, atol=1e-5)
                self.assertGreaterEqual(out[2], np.float32(0.03))
                self.assertEqual(out[0], 97.0 if h == 24 else 0.0)
                self.assertEqual(out[1], 89.0 if h <= 25 else 0.0)
                self.assertLessEqual(out.max(), 100)
            with self.assertRaises(ValueError):
                series.append(61, p[0], water[0], {})
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_missing_input_is_an_error(self) -> None:
        model = wet.Probability.load(DECISION)
        p = np.full(4, 0.2, "f")
        with tempfile.TemporaryDirectory() as tmp:
            series = wet.Rolling(model, Path(tmp))
            with self.assertRaises(ValueError):
                series.append(3, p, p, {})
            for i in range(1, 6):
                series.append(i, p, p, {})
            with self.assertRaises(ValueError):
                series.append(6, p, p, {})
            for i in range(6, 24):
                series.append(i, p, p, {"pop_6h": p * 100})
            with self.assertRaises(ValueError):
                series.append(24, p, p, {"pop_6h": p * 100})
            with self.assertRaises(ValueError):
                series.append(24, p, p, {"pop_6h": p * 100, "liquid_ge05": p * np.nan})
            self.assertEqual(series.next_hour, 24)


if __name__ == "__main__":
    unittest.main()
