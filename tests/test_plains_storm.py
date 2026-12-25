"""Observation masks, timing, growth, decay and paired echo verification."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.storm_features import (
    CHANNELS,
    RadarHistory,
    atmosphere,
    projection,
)
from pipeline.plains.storm_live import changes
from pipeline.plains.storm_model import (
    BINS,
    HEADS,
    EchoModel,
    chances,
    forecast,
    probabilities,
)
from pipeline.plains.storm_scores import paired, summarize


class StormTests(unittest.TestCase):
    def test_clear_and_dissipation(self) -> None:
        p = np.zeros((5, HEADS, BINS - 1), "f")
        p[0, :, :5] = 0.9
        p[2:, :, :6] = 0.9
        p[2, 1, :8] = 0.9
        initial = np.full((5, 3), -32.0, "f")
        initial[1:3] = 33
        initial[3, 0] = np.nan
        initial[4, 1] = np.nan
        z = forecast(p, np.full((HEADS, BINS - 1), 0.5, "f"), initial)
        self.assertTrue(np.all(z[0] >= 25))
        self.assertTrue(np.all(z[1] == -32))
        self.assertEqual(z[2, 1], z[2, 0])
        self.assertTrue(np.isnan(z[3, 0]) and np.isfinite(z[3, 1]))
        self.assertTrue(np.isfinite(z[4, 0]) and np.isnan(z[4, 1]))
        stats = changes(initial[:3, 0], initial[:3, 0], z[:3, 0])
        self.assertEqual((stats["formation"], stats["decay"]), (1, 1))

    def test_measured_and_upstream_context(self) -> None:
        old = np.full((35, 35), -32, "f")
        old[11, 11] = np.nan
        base = old.copy()
        base[15:18, 15:18] = 30
        flow = np.zeros((35, 35, 2), "f")
        history = RadarHistory(old, base, flow, base, base)
        self.assertTrue(np.isnan(history.initial[11, 11]).all())
        rows = np.array([16, 20])
        for h in range(1, 13):
            moved = history.advance(h)
            a = next(history.features(rows, rows, np.zeros((2, 40), "f"), moved))[1]
            self.assertEqual(a.shape, (2, CHANNELS))
            self.assertTupleEqual(tuple(a[:, 0]), (30, 0))
            self.assertTupleEqual(tuple(a[:, 25]), (30, 0))
            self.assertEqual(a[0, -3], h)
            self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            history.advance(2)

    def test_probabilities(self) -> None:
        logits = torch.zeros(8, HEADS, BINS)
        p = chances(logits).numpy()
        self.assertTrue((np.diff(p, axis=-1) <= 0).all())
        np.testing.assert_allclose(p[:, :, 0], (BINS - 1) / BINS, atol=1e-6)
        network = EchoModel().eval()
        result = probabilities([network], np.zeros((4, CHANNELS), "f2"))
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        self.assertTrue((np.diff(result, axis=-1) <= 0).all())

    def test_station_weather(self) -> None:
        places = np.column_stack(
            (np.arange(8) * 0.25 - 98, np.ones(8) * 41, np.arange(8) * 5)
        )
        w = projection(places, places[:3])
        np.testing.assert_allclose(np.asarray(w.sum(1)), 1, atol=1e-5)
        core = np.ones((8, 18), "f")
        upper = np.ones((8, 8, 5), "f")
        features = atmosphere(490000, 12, core, core, upper, places)
        self.assertEqual(features.shape, (8, 40))
        self.assertTrue(np.isfinite(features).all())
        with self.assertRaises(ValueError):
            atmosphere(490000, 13, core, core, upper, places)

    def test_pairing_and_false_alarms(self) -> None:
        rows, cols = np.indices((20, 20)).reshape(2, -1)
        launch = np.full((400, 3), -32.0, "f")
        launch[100:200] = 30
        obs = launch.copy()
        obs[:25] = 25
        obs[100:150] = -32
        obs[-1] = np.nan
        motion = launch.copy()
        motion[-2] = np.nan
        output = obs.copy()
        output[25:30] = 30
        output[150:155] = -32
        p = np.full((400, 3, 11), 0.5, "f")
        case = {
            "issue": 45,
            "h": 2,
            "truth": obs,
            "initial": launch,
            "motion": motion,
            "valid": np.isfinite(obs),
            "rows": rows,
            "cols": cols,
            "probability": p,
        }
        score = paired(case, output, 0, 20)
        x = summarize(np.vstack([score, score]), np.array([12, 15]), resample=True)
        self.assertEqual(x["usable"], 798)
        self.assertEqual(x["matched"], 796)
        self.assertEqual(x["growth"]["false"], 10)
        self.assertEqual(x["growth"]["misses"], 10)
        self.assertEqual(x["formation"]["observed"], 50)
        self.assertEqual(x["formation"]["incorrect"], 10)
        self.assertEqual(x["decay"]["correct"], 100)
        self.assertEqual(x["decay"]["incorrect"], 10)
        self.assertGreater(x["weekly_intervals"]["motion_csi"][0], 0)
