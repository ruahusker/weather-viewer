"""Regression checks for the isolated Astra runs and verification boundary."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.fart_astra import historical, operator, runner, schedule, score
from scripts.fart_unified import recover_radials as ties


class IsolatedForecast(TestCase):
    def test_logged_model_output_and_no_tools(self) -> None:
        self.assertEqual(operator.MODEL, "gpt-6.3-astra")
        cli = operator.command(*map(Path, ("x/codex", "schema", "image", "answer")))
        self.assertIn("--no-subagents", cli)
        self.assertEqual(cli[cli.index("--web-search") + 1], "disabled")
        self.assertIn("permissions.brief.network.enabled=false", cli)
        reply = {"zones": []}
        a = json.dumps(
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": json.dumps(reply)},
            }
        )
        b = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50}})
        self.assertEqual(operator.check_events(a + "\n" + b)["decision"], reply)
        for bad in (
            a,
            b,
            a + "\n" + a + "\n" + b,
            a.replace("agent_message", "command_execution") + "\n" + b,
        ):
            with self.assertRaises(ValueError):
                operator.check_events(bad)

    def test_frozen_schedule(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            pin = schedule.signed(root, {"issues": [2, 7]})
            p = root / f"{pin}.json"
            self.assertEqual(runner.read(p, pin)["issues"], [2, 7])
            p.write_text("{}")
            with self.assertRaises(ValueError):
                runner.read(p, pin)
            with self.assertRaises(ValueError):
                schedule.signed(root, {"issues": [2, 7]})

    def test_forecast_fields(self) -> None:
        mask = np.array([[True, True], [True, False]])
        zero = np.zeros_like(mask, dtype=np.float32)
        data = {k: np.where(mask, zero, np.nan) for k in runner.KEYS}
        state = runner.check_fields(data, 0, mask, (zero,) * 3)
        for k, v in {
            "rain": 1,
            "qpf": 1,
            "snowfrac": 0.5,
            "kuchera": 7,
            "snow10": 5,
        }.items():
            data[k][mask] = v
        runner.check_fields(data, 1, mask, state)
        for k, wrong in (
            ("dew", 2),
            ("gust", -1),
            ("rain", np.inf),
            ("qpf", 0.3),
            ("snow10", 6),
            ("kuchera", 22),
            ("snowfrac", -1),
        ):
            good = data[k][0, 0]
            data[k][0, 0] = wrong
            with self.assertRaises(ValueError):
                runner.check_fields(data, 1, mask, state)
            data[k][0, 0] = good
        with self.assertRaises(ValueError):
            runner.check_fields(data, 0, mask, state)
        data["temp"][1, 1] = 0
        with self.assertRaises(ValueError):
            runner.check_fields(data, 1, mask, state)

    def test_cutouts(self) -> None:
        page = {"patches": [[58, 80, 70]] * 112}
        targets = runner.targets(page)
        self.assertEqual(set(targets), {58, 59, 60})
        self.assertEqual(targets[60][-1], (335, (slice(16, 144), slice(6, 134))))
        page["patches"][0][0] = 59
        with self.assertRaises(ValueError):
            runner.targets(page)

    def test_missing_earlier_imagery_isnt_forward_filled(self) -> None:
        t = historical.PRACTICE
        with TemporaryDirectory() as home, patch.object(historical.obs, "SIZE", (2, 2)):
            p = Path(home)
            image, receipt = historical.channels(p, p, {}, t, t - 1, None)
            self.assertTrue(np.isnan(image).all())
            self.assertIsNone(receipt)
            with self.assertRaises(ValueError):
                historical.channels(p, p, {}, t, t, None)

    def test_mixed_receipt_denominator(self) -> None:
        c = np.zeros((2, 10))
        c[0, 1] = 30
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            score.aggregate([{next(iter(score.ref.ECHO)): {"5": c}}], [{}])

    def test_metric_conversion_never_turns_missing_into_rain(self) -> None:
        obs = np.zeros((3, 10))
        obs[:, 0] = 32
        obs[:, 8] = [0.5, np.nan, 1.0]
        out = score.surface(obs, np.array([1, 1, 0], bool))
        np.testing.assert_allclose(out["rain"], [12.7, np.nan, np.nan])
        np.testing.assert_array_equal(out["temp"], 0)
        np.testing.assert_allclose(score.convert("speed", np.array([10.0])), [4.4704])
        np.testing.assert_allclose(score.convert("rain", np.array([1.0])), [25.4])


class ScanOrder(TestCase):
    def test_only_identical_azimuths_can_be_reassigned(self) -> None:
        rng = np.random.default_rng(820)
        angles = rng.permutation(np.arange(720) * 0.5)
        bearings = np.array([0.1, 2.3, 159, 178.11, 359.95, 42.5])
        for n in range(2):
            if n:
                angles = np.concatenate([angles, angles[::5]])
            ix, ok = ties.RAYS(angles, bearings)
            for method in (ties.scalar_equal, ties.reverse_equal):
                jx, valid = method(angles, bearings)
                np.testing.assert_array_equal(angles[ix], angles[jx])
                np.testing.assert_array_equal(valid, ok)
                if not n:
                    np.testing.assert_array_equal(jx, ix)

    def test_non_interchangeable_measurements_are_rejected(self) -> None:
        with (
            patch.object(
                ties, "RAYS", return_value=(np.zeros(1, "i"), np.ones(1, bool))
            ),
            patch.object(
                ties.np, "argsort", side_effect=[np.array([0, 1]), np.array([1, 0])]
            ),
            self.assertRaises(ValueError),
        ):
            ties.scalar_equal(np.array([0.1, 0.2]), np.array([0.11]))
