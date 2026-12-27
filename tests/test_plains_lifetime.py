"""Regression checks for FART's isolated echo growth and clearing replay."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.fart_lifetime import (
    calendar,
    collect,
    labels,
    response,
    roster,
    train,
    weather,
)
from scripts.fart_moisture import storm_fit, storm_labels
from scripts.fart_moisture.rain_samples import timestamp

PLAN = Path(__file__).resolve().parents[1] / "docs/fart-lifetime-days-20261227.json"


class Schedule(unittest.TestCase):
    def test_forecasts_without_access_to_radar(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "design.json"
            shutil.copyfile(PLAN, path)
            scans = collect.tasks(folder)
            self.assertEqual(len(scans), 5760)
            lookup = set(scans)
            plan = roster.order(folder)
            self.assertEqual(len(plan), 13440)
            self.assertEqual(len(plan) % weather.BATCH, 0)
            hours = set()
            for site, job, length in plan:
                self.assertEqual(length, 3)
                for h in range(job["lead"] - 2, job["lead"] + 1):
                    self.assertIn((site, job["issue"] + h), lookup)
                    hours.add(h)
            self.assertEqual(hours, set(range(13, 61)))
            records = roster.days(folder)
            with self.assertRaises(ValueError):
                calendar.validate(records, {records[0]["valid"] - 2: set()})
            with self.assertRaises(ValueError):
                calendar.validate(
                    records, {records[0]["valid"] + 8: {records[0]["sites"][0]}}
                )
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                roster.days(folder)

    def test_immutable_signature(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "identity.json"
            weather.keyfile(path, {"identity": 1})
            weather.keyfile(path, {"identity": 1})
            with self.assertRaises(ValueError):
                weather.keyfile(path, {"identity": 2})


class Transitions(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((2, 128, 128), "f")
        self.cells = np.zeros((128, 128, 2), "f")

    def test_eastward_band_is_both_local_exit_and_moving_survival(self) -> None:
        self.y[0, 22:27, 12:17] = 20.0
        self.y[1, 22:27, 17:22] = 20.0
        self.cells[..., 0] = 5.0
        counts = labels.measures(self.y, self.cells)
        self.assertEqual(counts[2, 0, 0, 2, 0], 25)
        self.assertEqual(counts[2, 1, 0, 0, 2], 25)
        self.assertEqual(counts[2, 1, 1, 2, 2], 25)
        self.assertEqual(counts[2, 1, 1, 0, 2], 0)
        outcomes = response.targets(counts)
        np.testing.assert_array_equal(
            outcomes[2, 1, :, 0], [25, 25, 25, 0, 0, 0, 0, 25]
        )
        self.assertEqual(outcomes[2, 0, 4, 0], 0)
        self.assertEqual(outcomes[2, 0, 4, 1], 25)

    def test_separate_weakening_and_intensification(self) -> None:
        self.y[0, 12:17, 12:17] = 5
        self.y[0, 12:17, 17:22] = 34
        self.y[1, 12:17, 12:17] = 20
        self.y[1, 12:17, 17:22] = 19.99
        outcome = response.targets(labels.measures(self.y, self.cells))
        np.testing.assert_array_equal(outcome[0, 0, 3], [25, 25])
        np.testing.assert_array_equal(outcome[0, 1, 4], [0, 25])
        np.testing.assert_array_equal(outcome[0, 1, 0], [25, 25])
        np.testing.assert_array_equal(outcome[:, :, 2:5], outcome[:, :, 5:8])

    def test_ignore_unknown_neighbors_and_no_wrap(self) -> None:
        self.y[0, :, 12] = np.nan
        self.y[0, :, 13:17] = 21
        self.y[1, :, 12:17] = 20
        self.cells[..., 0] = 0.5
        a = labels.measures(self.y, self.cells)
        self.assertEqual(a[0, 0, 0].sum(), 20)
        self.assertEqual(a[0, 0, 1].sum(), 15)
        self.assertEqual(a[0, 0, 1, 2, 2], 15)
        self.cells[..., 0] = 23
        b = labels.measures(self.y, self.cells)
        self.assertFalse(b[:, :2, 1].any())
        self.y[1] = np.nan
        self.assertFalse(labels.measures(self.y, self.cells).any())

    def test_shift_weights_and_gradient(self) -> None:
        self.y[0, :, 13:17] = 21
        self.y[1, :, 12:17] = 20
        self.cells[..., 0] = 0.5
        a = labels.measures(self.y, self.cells)
        self.assertEqual(a[0, 0, 1, 2, 2], 17.5)
        self.assertEqual(a[0, 0, 1, 0, 2], 7.5)
        target = torch.from_numpy(response.targets(a)[0, :1])
        logits = torch.zeros((1, 8), requires_grad=True)
        weights = torch.tensor(response.WEIGHT)
        loss = response.objective(logits, torch.zeros_like(logits), target, weights)
        loss.backward()
        self.assertLess(logits.grad[0, 7].item(), 0)
        self.assertEqual(logits.grad[0, 6].item(), 0)

    def test_no_clone_predictors(self) -> None:
        n = 3
        raw = np.zeros((n, len(storm_labels.COLUMNS)), "f")
        raw[:, 0:2] = [0.15, 0.5]
        for mode in response.MODES:
            x = response.features(raw, np.arange(n) * 24, mode)
            self.assertTrue(np.isfinite(x).all())
            tmp = raw.copy()
            tmp[:, 6:11] = 1.0
            np.testing.assert_array_equal(x, response.features(tmp, 0, mode))
            net = response.Hazard(mode)
            output, _ = net(torch.from_numpy(x))
            self.assertEqual(output.shape, (3, 8))
            np.testing.assert_allclose(output.detach().numpy(), x[:, :8])
            self.assertFalse(np.array_equal(x, response.features(raw, 10, mode)))
        raw[:, 0] = 0.7
        with self.assertRaises(ValueError):
            response.features(raw, 0, "supply")

    def test_blocked_splits_and_no_training_after_2025(self) -> None:
        start = timestamp(2025)
        dates = np.repeat(np.arange(start, timestamp(2026), 24), 4)
        weeks = (dates - start) // 168
        seen = np.zeros(len(dates), int)
        for k in range(storm_fit.K):
            fit, test = train.split(dates, k)
            self.assertFalse(np.any(fit & test))
            self.assertFalse(
                np.isin(weeks[fit], np.unique(weeks[test])[:, None] + [-1, 0, 1]).any()
            )
            seen += test
        self.assertTrue(np.all(seen == 1))
        for k in train.FOLDS:
            with self.assertRaises(ValueError):
                train.split(np.array([start, timestamp(2026)]), k)


if __name__ == "__main__":
    unittest.main()
