"""Separate checks of published fields and raw tracked fields on December 28."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import handoff_followup as back


class HandoffFollowupTests(unittest.TestCase):
    def test_identical_valid_hours(self) -> None:
        for lead in (3, 4):
            self.assertEqual(
                [i + lead for i in back.ISSUES if lead in back.valid_leads(i)],
                list(back.VALID),
            )
        with self.assertRaises(ValueError):
            back.valid_leads(20)

    def test_later_sample_must_be_the_published_grid(self) -> None:
        t = "2026122818"
        mask = np.ones((25, 25), bool)
        values = np.full(mask.sum(), -32, dtype="f")
        values[3:28] = 20
        final = values.copy()
        final[1] = 35
        with (
            TemporaryDirectory() as work,
            patch.object(back.grid, "mask", return_value=mask),
        ):
            d = Path(work)
            folder = d / "plains/experiments/tracked" / t
            folder.mkdir(parents=True)
            np.savez(
                folder / "f04.npz", issue=t, lead=4, tracked=values, composite=final
            )
            layers, _ = back.before_final(d, 18, 4, final)
            np.testing.assert_array_equal(layers[2], final)
            self.assertLess((layers[1] >= 20).sum(), (values >= 20).sum())
            with self.assertRaises(ValueError):
                back.before_final(d, 18, 4, values)
            with self.assertRaises(ValueError):
                back.before_final(d, 18, 5, final)

    def test_area_and_loss_are_separate(self) -> None:
        truth = np.full((38, 42), -32, dtype="f")
        truth[12:16, 23:25] = 35
        earlier = truth.copy()
        earlier[12:16, 3:5] = 25
        mid = truth.copy()
        mid[14:16, 23:25] = 22
        later = mid.copy()
        later[12:14, 23:25] = -32
        row = back.checks(
            truth, {"tracked": earlier, "filtered": mid, "final": later}, 2026122822
        )
        raw = row["tracked-final"]["20"]
        self.assertEqual(raw[1][0][3], 4)
        self.assertEqual(raw[0][0][3], 8)
        self.assertEqual(raw[0][1][2], 4)
        self.assertEqual(raw[0][1][3], 4)
        self.assertEqual(row["tracked-filtered"]["35"][1][0][2], 4)
        with self.assertRaises(ValueError):
            back.checks(truth, {}, 2026122822)


if __name__ == "__main__":
    unittest.main()
