"""Supplementary controls cannot promote a failed arm or open a reserve."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.fart_unified import trial_decision as trial


def sample() -> dict:
    screen = {
        "twenty": {
            "fss33": {"change": 0.011},
            "far": {"change": 0.0},
            "false_per_1000": {"change": 3.0},
        },
        "equal_area20": {"change": 0.0001},
    }
    return {k: {"rho90": copy.deepcopy(screen)} for k in ("all", "separate")}


class Trial(unittest.TestCase):
    def test_exact_allowance_passes(self) -> None:
        cases = sample()
        self.assertFalse(trial.concerns(cases))
        cases["all"]["rho90"]["twenty"]["false_per_1000"]["change"] += 0.001
        self.assertTrue(trial.concerns(cases))

    def test_two_precision_reversals(self) -> None:
        cases = sample()
        cases["all"]["rho90"]["twenty"]["far"]["change"] = 0.00001
        self.assertFalse(trial.concerns(cases))
        cases["separate"]["rho90"]["twenty"]["far"]["change"] = 0.00001
        self.assertTrue(trial.concerns(cases))

    def test_equal_area_has_to_improve(self) -> None:
        cases = sample()
        cases["all"]["rho90"]["equal_area20"]["change"] = 0
        self.assertTrue(trial.concerns(cases))

    def test_invalid_scores_cannot_pass(self) -> None:
        cases = sample()
        for invalid in (None, float("nan"), float("inf")):
            cases["all"]["rho90"]["twenty"]["far"]["change"] = invalid
            with self.assertRaises(ValueError):
                trial.concerns(cases)
        del cases["all"]
        with self.assertRaises(ValueError):
            trial.concerns(cases)

    def test_no_publication_or_late_selection(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            with self.assertRaises(ValueError):
                trial.decide(base, "abc", "promote")
            truth = base / "storm/reserve/truth"
            truth.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Forecast stage closed"):
                trial.decide(base, "abc", "independent check")
            truth.rmdir()
            (trial.blind_run.folder(base) / "method.json").touch()
            with self.assertRaisesRegex(ValueError, "must follow"):
                trial.decide(base, "abc", "independent check")

    def test_only_independent_check_and_immutable_after_selection(self) -> None:
        cases = sample()
        receipt = {"summary": {"failed": ["primary"], "checks": {"primary": False}}}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(trial.blind_run, "development"),
            patch.object(trial.blind_score, "replay") as verify,
            patch.object(trial.archive, "read", return_value=receipt),
            patch.object(trial, "confirm", return_value=cases),
        ):
            base = Path(d)
            record = base / "unified/selection-20261228.json"
            cases["all"]["rho90"]["twenty"]["far"]["change"] = 0.01
            cases["separate"]["rho90"]["twenty"]["far"]["change"] = 0.01
            with self.assertRaisesRegex(ValueError, "Preserve"):
                trial.decide(base, "abc", "independent check")
            self.assertFalse(record.exists())
            cases["all"]["rho90"]["twenty"]["far"]["change"] = 0
            verify.reset_mock()
            sha = trial.decide(base, "abc", "independent check")
            self.assertEqual(sha, trial.digest(record))
            self.assertEqual(verify.call_count, 2)
            item = json.loads(record.read_text())
            self.assertFalse(item["qualified_for_release"])
            self.assertTrue(item["comparison_only"] and item["locked"])
            self.assertEqual(item["name"], "survival-constant")
            with self.assertRaisesRegex(ValueError, "changed"):
                trial.decide(base, "abc", "reject")
            self.assertEqual(sha, trial.digest(record))
            self.assertFalse((base / "storm").exists())
