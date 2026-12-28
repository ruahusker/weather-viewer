"""Regression checks for the independent forecast path and signed history."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.fart_unified import (
    continental_amount,
    lagged,
    portable_model,
    portable_score,
    trio_maps,
)
from scripts.fart_unified import portable_weather as weather


class PortableModel(unittest.TestCase):
    def test_replay_matches_frozen_branch_sensor_rules(self) -> None:
        net = portable_model.forecast.net
        group = {
            key: [net.Storm(width=8).eval() for _ in range(3)]
            for key in portable_model.PARENTS
        }
        source = (
            np.random.default_rng(548).normal(size=(2, 12, 12, net.TOTAL)).astype("f2")
        )
        a = portable_model.arrays.Launch(
            61, np.array(["JAX", "FSX"]), np.array([13, 60]), source
        )

        def predictions(nets: list, sample) -> np.ndarray:
            return portable_model.forecast.execute({"model": nets}, sample, "cpu")[0]

        expected = [
            predictions(v, trio_maps.allowed(a, k == "pairs-matched"))
            for k, v in group.items()
        ]
        saved = source.copy()
        portable_model.match_sensors(SimpleNamespace(nets=group))
        for i, (key, nets) in enumerate(group.items()):
            np.testing.assert_array_equal(predictions(nets, a), expected[i])
            for member in nets:
                self.assertTrue(torch.all(member.mask[:, : net.SKY] == 1))
                self.assertTrue(
                    torch.all(member.mask[:, net.SKY :] == int(key == "full"))
                )
        np.testing.assert_array_equal(source, saved)
        with self.assertRaises(ValueError):
            portable_model.match_sensors(SimpleNamespace(nets=group))

    def test_reject_unsigned_or_wrong_sample_before_scoring(self) -> None:
        with patch.object(portable_score.arrays, "receipt", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                portable_score.evaluate(Path("dummy"), "fit", "")
            with self.assertRaises(ValueError):
                portable_score.evaluate(Path("dummy"), "reserve", "0" * 64)

    def test_matching_underground_columns(self) -> None:
        x = np.zeros((2, 3, 14), "f")
        x[0, 0, 10:12] = np.nan
        y = x.astype("f2")
        self.assertTrue(weather.matches(x, y))
        y[0, 0, 11] = 0
        self.assertFalse(weather.matches(x, y))
        for i, value in ((9, np.nan), (12, np.nan), (11, np.inf)):
            z = x.copy()
            z[0, 0, i] = value
            self.assertFalse(weather.matches(z, z.astype("f2")))

    def test_same_operational_adjustment(self) -> None:
        state = np.random.default_rng(57)
        shape = (68, 93)
        valid = state.random(shape) > 0.1
        base = np.where(valid, state.uniform(-32, 50, shape), -32).astype("f")
        trial = np.where(
            valid & (base < 35), state.uniform(-31, 34.86, shape), base
        ).astype("f")
        recent = tuple(state.uniform(-32, 49, shape).astype("f") for _ in range(2))
        earlier = np.stack([lagged.encode(z, valid) for z in recent])
        for h in (35, 36, 47, 60):
            y = portable_model.defend(base, trial, valid, earlier, h)
            expected = continental_amount.revise(recent, base, trial, valid, h)
            np.testing.assert_array_equal(y, expected)
            np.testing.assert_array_equal(y[y >= 35], base[y >= 35])
            np.testing.assert_array_equal(y >= 5, trial >= 5)
        invalid = earlier.copy()
        invalid[0, valid] = lagged.UNKNOWN
        with self.assertRaises(ValueError):
            portable_model.defend(base, trial, valid, invalid, 60)

    def test_masked_values(self) -> None:
        a = np.array([[20, 20, 34, 4, 12, 0, 3]], "f")
        b = np.array([[20, 19, 35, 5, 18, 0, np.nan]], "f")
        ok = np.isfinite(b)
        out = weather.differences(a, b, ok)
        self.assertEqual(out["area"], 6)
        self.assertEqual(
            out["thresholds"], {"5": [4, 5, 1], "20": [3, 2, 1], "35": [0, 1, 1]}
        )
        self.assertEqual(out["maximum"], 6)
        with self.assertRaises(ValueError):
            weather.differences(a, b, ~ok)

    def test_development_only(self) -> None:
        with self.assertRaises(KeyError):
            portable_model.preflight(Path("dummy"), "reserve", 0)
        with self.assertRaises(KeyError):
            weather.preflight(Path("dummy"), "reserve", 0)

    def test_grid_identity(self) -> None:
        with self.assertRaises(ValueError):
            weather.forecast_grid(
                None, np.array(["JAX", "JAX"]), np.array([16, 16]), {}, None, {}
            )
        with self.assertRaises(ValueError):
            weather.five(None, None, "JAX", 59)

    def test_prior_missing_never_wet(self) -> None:
        valid = np.array([[True, True], [False, True]])
        b = np.array([[14, 13], [-32, 5]], "f")
        trial = np.array([[24, 25], [-32, 22]], "f")
        past = np.array([[[79, 80], [255, 0]], [[79, 0], [255, 83]]], "u1")
        np.testing.assert_array_equal(
            portable_model.defend(b, trial, valid, past, 36),
            np.array([[24, 19], [-32, 13.5]], "f"),
        )

    def test_earlier_issuance_never_reads_later_radar(self) -> None:
        a = np.zeros((2, 128, 128), "f")
        with (
            patch.object(weather.local, "data_for", side_effect=AssertionError),
            patch.object(
                weather.records, "surface_history", side_effect=AssertionError
            ),
            patch.object(weather.arrays, "read_file", side_effect=AssertionError),
        ):
            z = portable_model.defend(a[0], a[1], a[0].astype(bool), np.empty(0), 15)
            np.testing.assert_array_equal(z, a[1])


class ReproductionChecks(unittest.TestCase):
    def test_invalid_support(self) -> None:
        from scripts.fart_unified import portable_replay as check

        with self.assertRaises(ValueError):
            check.run(Path("dummy"), "reserve", 0, True)

    def test_equal_area_different_location(self) -> None:
        from scripts.fart_unified import portable_replay as check

        n = 6
        z = np.zeros((n, 128, 128), "f")
        ok = np.ones_like(z, bool)
        h = np.array([13, 14, 15, 36, 37, 38])
        s = np.array(["JAX"] * n)
        row = weather.choices.Pair(1, s, h, z, z, ok, np.empty((n, 0), "f"))
        case = weather.Issued(
            row, ~ok, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), {}
        )
        a = z.copy()
        a[3, 2:5, 5] = 21
        b = np.flip(a, 2)
        report = check.validate_reference(case, a, b, h, ok)
        self.assertEqual(report["36-60"]["thresholds"]["20"], [3, 3, 6])
        self.assertEqual(report["13-15"]["maximum"], 0)
        self.assertNotIn("16-35", report)
        with self.assertRaises(ValueError):
            check.validate_reference(case, a, b, h + 1, ok)
        with self.assertRaises(ValueError):
            check.validate_reference(case, a, b, h, ~ok)


class IndependentForecastFiles(unittest.TestCase):
    def setUp(self) -> None:
        from scripts.fart_unified import portable_pairs as files

        self.files = files
        self.t = 106
        self.info = {
            "cases": [{"sites": ["JAX"], "issue": self.t, "lead": 36}],
            "centers": {"JAX": [2, 9]},
        }
        x = np.zeros((3, 128, 128), "f")
        x[0, 1, 2] = 19.99999
        self.dry = x == 0
        y = x.copy()
        y[0, 1, 2] = 20.00001
        self.pair = weather.choices.Pair(
            self.t,
            np.array(["JAX"] * 3),
            np.arange(36, 39),
            x,
            y,
            x >= 0,
            np.empty(0, "f"),
        )

    def test_fixed_archive_precision(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            home = Path(temp)
            pin = self.files.save(home, "example", self.info, self.pair, self.dry)
            self.assertEqual(
                self.files.completed(home, "example", self.info, self.t), pin
            )
            path = home / f"{self.t}.npz"
            row, _ = self.files.read_pair(path, pin, self.info, self.t, "example")
            self.assertLess(row.b[0, 1, 2], 20)
            self.assertGreater(row.m[0, 1, 2], 20)
            with self.assertRaises(ValueError):
                self.files.read_pair(path, pin, self.info, self.t, "other")
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                self.files.completed(home, "example", self.info, self.t)

    def test_invalid_geography_or_lead(self) -> None:
        with self.assertRaises(ValueError):
            self.files.design("reserve")
        self.files.validate(self.info, self.t, self.pair, self.dry)
        self.pair.mask[0, 1, 2] = False
        with self.assertRaises(ValueError):
            self.files.validate(self.info, self.t, self.pair, self.dry)
        self.pair.mask[0, 1, 2] = True
        self.pair.h[1] += 1
        with self.assertRaises(ValueError):
            self.files.validate(self.info, self.t, self.pair, self.dry)

    def test_supported_wet_never_dry(self) -> None:
        self.dry[0, 1, 2] = True
        with self.assertRaises(ValueError):
            self.files.validate(self.info, self.t, self.pair, self.dry)
