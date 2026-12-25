"""Verify that validation for a short GLM forecast cannot approve longer leads."""

from __future__ import annotations

import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Use the forecast environment")
class FlashActivity(unittest.TestCase):
    def setUp(self) -> None:
        from pipeline.plains import short_flashes, verify_short_flashes

        self.check = verify_short_flashes
        with patch.object(short_flashes, "digest", return_value="test"):
            self.rules = short_flashes.plan(Path("."))
        self.starts = np.repeat(np.arange(100) * 72, 12)
        self.leads = np.tile(np.repeat([1, 2, 3], 4), 100)
        self.actual = np.tile([0.0, 1.0, 0.0, 2.0], 300)
        self.activity = 0.9 * self.actual
        self.reference = 0.6 * self.actual

    def test_both_inputs_and_every_lead_are_required(self) -> None:
        self.assertEqual(len(set(self.rules["intervals"])), 464)
        result = self.check.score(
            self.starts, self.leads, self.actual, self.activity, self.reference, 0.75
        )
        self.assertEqual(result["blocks"], 100)
        self.assertAlmostEqual(result["all"]["gain"], 1 - 1 / 16)
        self.assertGreater(result["interval95"][0], 0)
        self.assertFalse(self.check.eligible({"direct": result}, self.rules))
        both = {"direct": result, "adjusted": deepcopy(result)}
        self.assertTrue(self.check.eligible(both, self.rules))
        for key, invalid in (("gain", -0.02), ("days", 89), ("positive", 99)):
            altered = deepcopy(both)
            altered["direct"]["leads"]["2"][key] = invalid
            self.assertFalse(self.check.eligible(altered, self.rules))
        both["adjusted"]["interval95"][0] = 0
        self.assertFalse(self.check.eligible(both, self.rules))

    def test_short_test_never_includes_future_or_missing_targets(self) -> None:
        for lead, value in ((0, 0.0), (4, 0.0), (1, np.nan)):
            self.leads[0] = lead
            self.actual[0] = value
            with self.assertRaises(ValueError):
                self.check.score(
                    self.starts,
                    self.leads,
                    self.actual,
                    self.activity,
                    self.reference,
                    0.75,
                )

    def test_paired_blocks_preserve_station_duplicates(self) -> None:
        activity = self.activity.copy()
        activity[:120] = 0
        args = self.starts, self.leads, self.actual, activity, self.reference
        first = self.check.score(*args, 0.75)
        second = self.check.score(*(np.repeat(a, 2) for a in args), 0.75)
        np.testing.assert_allclose(first["interval95"], second["interval95"])
        self.assertGreater(first["all"]["gain"], 0.01)
        self.assertLess(first["interval95"][0], 0)
        self.assertFalse(
            self.check.eligible({"direct": first, "adjusted": second}, self.rules)
        )
