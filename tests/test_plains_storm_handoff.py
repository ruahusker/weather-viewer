"""Checks for the F03–F04 radar diagnosis and the independent review."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pipeline.plains import grids, refl_gen, storm_model
from scripts.fart_unified import blind_report, blind_review
from scripts.fart_unified import handoff_diagnosis as analysis
from scripts.fart_unified import handoff_fields as issued
from scripts.fart_unified import handoff_flag as flag
from scripts.fart_unified import handoff_placement as rank


class HandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)

    def test_sealed_issue(self) -> None:
        k, t, h = issued.PARAMS[0], issued.ISSUES[0], 3
        p = self.temp / f"{t}-{k}-{h:02d}.npz"
        original = np.array([-32.0, 5.0, 19.99, 20.0, 34.99, 35.0], dtype="f")
        values = {"name": k, "stamp": t, "hour": h, "codes": grids.pack(k, original)}
        signature = issued.save(p, values)
        self.assertEqual(issued.save(p, values), signature)
        record = {t: {"fields": {k: {"hours": {str(h): {"sha": signature}}}}}}
        read = issued.load(self.temp, record, t, k, h)
        np.testing.assert_array_equal(read, original)
        self.assertEqual(analysis.area(read), [5, 3, 1])
        with self.assertRaises(ValueError):
            issued.save(p, dict(values, hour=4))
        with self.assertRaises(ValueError):
            issued.load(self.temp, record, t, k, 13)
        with p.open("ab") as dest:
            dest.write(b"changed")
        with self.assertRaises(ValueError):
            issued.load(self.temp, record, t, k, h)
        with self.assertRaises(ValueError):
            issued.capture(self.temp, "2026122716", self.temp)

    def test_raw_median_and_final_are_distinct(self) -> None:
        t = "2026122816"
        dest = self.temp / "plains/experiments/tracked" / t
        dest.mkdir(parents=True)
        mask = np.ones((11, 11), bool)
        mask[0] = False
        raw = np.full(mask.shape, -32, dtype="f")
        raw[2, 2] = 35
        raw[5:8, 5:8] = 22
        forecast = np.full(mask.sum(), 18, dtype="f")
        np.savez(
            dest / "f04.npz", issue=t, lead=4, tracked=raw[mask], composite=forecast
        )
        with patch.object(analysis.grid, "mask", return_value=mask):
            layers, _ = analysis.raw(self.temp, t, 4)
            with self.assertRaises(ValueError):
                analysis.raw(self.temp, t, 3)
        self.assertEqual(analysis.area(layers[0]), [10, 10, 1])
        self.assertEqual(analysis.area(layers[1]), [5, 5, 0])
        np.testing.assert_array_equal(
            layers[1], refl_gen.despeckle_input_dbz(raw)[mask]
        )
        np.testing.assert_array_equal(layers[2], forecast)

    def test_masked_truth_is_not_clear(self) -> None:
        y = np.zeros((23, 23), dtype="f")
        y[1, 1] = np.nan
        y[12, 12] = 35
        control = np.nan_to_num(y, nan=55)
        trial = control.copy()
        trial[12, 12] = 18
        with patch.object(analysis.score_live, "image", side_effect=lambda x: x):
            r = analysis.skill(y, [control, trial])
            with self.assertRaises(ValueError):
                analysis.skill(y, [y * np.nan])
        self.assertEqual(r["20"][0][:4], [528, 1, 1, 1])
        self.assertEqual(r["20"][1][:4], [528, 1, 0, 0])
        self.assertGreater(r["20"][0][-1], 0)
        self.assertAlmostEqual(r["20"][0][-2], r["20"][0][-1])

    def test_only_flag_changes(self) -> None:
        for h in flag.LEADS:
            x = np.zeros((3, storm_model.CHANNELS), dtype="f2")
            x[:, -3:] = (h, np.exp(-h / 2.5), int(h <= 3))
            before = x.copy()
            other = flag.flip(x, h)
            np.testing.assert_array_equal(x, before)
            np.testing.assert_array_equal(other[:, :-1], x[:, :-1])
            self.assertTrue((other[:, -1] == 1 - x[:, -1]).all())
            with self.assertRaises(ValueError):
                flag.flip(other, h)
            x[1, -3] = 7
            with self.assertRaises(ValueError):
                flag.flip(x, h)

    def test_exchange_gains_and_losses(self) -> None:
        truth = np.array([25, 0, 40, 4, np.nan, 40])
        unchanged = np.array([23, 20, 10, 0, 40, np.nan])
        changed = np.array([10, 0, 35, 21, 0, np.nan])
        result = flag.changed_counts(truth, [unchanged, changed])
        self.assertEqual(result[0, 1].tolist(), [4, 2, 2, 1, 0, 0, 0, 0])
        self.assertEqual(result[1, 1].tolist(), [4, 2, 2, 1, 2, 2, 1, 1])
        self.assertEqual(result[1, 2].tolist(), [4, 1, 1, 1, 0, 1, 0, 1])
        with self.assertRaises(ValueError):
            flag.changed_counts(truth, [unchanged, np.nan_to_num(changed)])

    def test_ranking_ties_and_support(self) -> None:
        order = np.array([3, 1, 2, 0])
        values = np.array([22.0, 22.0, 23.0, 21.0])
        self.assertEqual(
            rank.choose(values, 2, order).tolist(), [False, True, True, False]
        )
        self.assertFalse(rank.choose(values, 0, order).any())
        self.assertTrue(rank.choose(values, 4, order).all())
        with self.assertRaises(ValueError):
            rank.choose(values, 5, order)
        with self.assertRaises(ValueError):
            rank.choose(np.array([np.nan]), 1, np.array([0]))

    def test_same_predicted_area_with_different_intensity(self) -> None:
        obs = np.zeros((31, 31), dtype="f")
        obs[5, 5] = np.nan
        obs[11, 11] = 40
        forecasts = np.zeros((2, 31, 31), dtype="f")
        forecasts[:, 5, 5] = 50
        forecasts[0, 11, 11:13] = [39, 37]
        forecasts[1, 11, 11:13] = [27, 36]
        result = rank.placement(obs, forecasts, 0)
        bins = np.asarray(result["bins"])
        self.assertEqual(bins.sum(), 960)
        self.assertEqual(bins[3, 3, 2], 1)
        self.assertEqual(bins[0, 3, 3], 1)
        self.assertEqual(result["35"][0][0][:4], [960, 1, 2, 1])
        self.assertEqual(result["35"][0][1][:4], [960, 1, 1, 1])
        self.assertEqual(result["35"][1][1][:4], [960, 1, 1, 0])
        with self.assertRaises(ValueError):
            rank.placement(obs, forecasts[0], 0)
        with self.assertRaises(ValueError):
            rank.placement(obs[:5, :5], forecasts[:, :5, :5], 0)
        with self.assertRaises(ValueError):
            rank.matched(self.temp, {}, "2026121018")


class IndependentReviewTests(unittest.TestCase):
    def test_boundary_and_missing_window(self) -> None:
        obs = np.zeros((3, 128, 128), dtype="f")
        obs[0] = np.nan
        obs[1:, 50, 50] = 20
        x = np.zeros((3, 2, 128, 128), dtype="f")
        x[1:, 1, 50, 50] = 20
        totals, timing, n = blind_review.count(34, obs, x)
        self.assertEqual(n.tolist(), [1, 1])
        self.assertEqual(totals[:, 0, 3].tolist(), [0, 0])
        self.assertEqual(totals[:, 1, 3].tolist(), [1, 1])
        self.assertEqual(timing[1, 1].sum(), 0)
        tally = blind_review.Tally()
        tally.add(1, (totals, timing, n))
        self.assertEqual(tally.forecasts, 3)
        with self.assertRaises(ValueError):
            tally.verify({}, 2)

    def test_protected_intensities_and_hours(self) -> None:
        obs = np.zeros((3, 128, 128), dtype="f")
        x = np.zeros((3, 2, 128, 128), dtype="f")
        x[0, 0, 2, 2] = 6
        with self.assertRaises(ValueError):
            blind_review.count(15, obs, x)
        x[0, :, 2, 2] = [35, 35.1]
        with self.assertRaises(ValueError):
            blind_review.count(16, obs, x)
        x[0, :, 2, 2] = [35, 34]
        with self.assertRaises(ValueError):
            blind_review.count(58, obs, x)
        x[0, :, 2, 2] = [0, np.nan]
        with self.assertRaises(ValueError):
            blind_review.count(18, obs, x)

    def test_receipt_and_illustration_binding(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            plots = np.array([0, 35, np.nan])
            result = blind_review.save(base, "abc", plots)
            self.assertEqual(blind_review.save(base, "abc", plots), result)
            with self.assertRaises(ValueError):
                blind_review.save(base, "bad", plots)
            with self.assertRaises(ValueError):
                blind_review.save(base, "abc", plots + 1)
            with self.assertRaises(ValueError):
                blind_review.inputs(base, "other", True)
            with self.assertRaises(FileNotFoundError):
                blind_report.load(base, "f" * 64, False)
