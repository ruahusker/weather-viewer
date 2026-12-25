"""Test withheld outcomes, hardware failures and bounds for the optional daily learner."""

from __future__ import annotations

import os
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import eye


@unittest.skipUnless(find_spec("torch"), "Use the isolated forecast environment")
class DailyUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        from pipeline.plains import feedback as fb
        from pipeline.plains import online, online_fit

        self.fb, self.online, self.fit = fb, online, online_fit
        n = 128
        self.now = 24 * 20500
        self.points = np.tile([-99, 40, 350], (n, 1)).astype(np.float32)
        self.projection = eye(n, format="csr", dtype=np.float32)
        t = np.arange(self.now - 24 * 23, self.now)
        shape = (len(t), len(fb.LEADS), n, len(fb.FIELDS))
        initial = np.broadcast_to(online.CENTER[: online.N], (len(t), n, online.N))
        base = np.broadcast_to(online.CENTER, shape)
        actual = base.copy()
        actual[..., 0] += 1.5
        self.data = fb.Cases(t, base, actual, initial=initial)
        self.initial = initial[-1]
        self.model = fb.Adaptive.neutral(n, self.now)
        weights = np.zeros(online_fit.SIZE, online_fit.WIRE)
        weights[-online.N] = 1.5
        self.weights = weights.tobytes()

    def test_daily_fit_cutoff_and_missing_labels(self) -> None:
        sample = self.online.sample(self.now, self.data, self.points)
        self.fit.validate(sample)
        self.data.actual[self.data.valid > self.now - self.fb.HOLD] = -100
        np.testing.assert_array_equal(sample, self.online.sample(self.now, self.data, self.points))
        self.data.actual[..., 1] = np.nan
        dropped = self.online.sample(self.now, self.data, self.points)
        self.assertFalse(dropped[:, -self.online.N + 1].any())
        self.data.actual[:] = np.nan
        self.assertIsNone(self.online.sample(self.now, self.data, self.points))

    def test_lags_match_only_past_issues_and_initial_reports(self) -> None:
        now, size = self.now, self.online.N
        sites = np.arange(3)
        times = now + np.array([-24, -6, -2, 0, 1])
        base = self.data.base[: len(times), :, : len(sites)].copy()
        base[0, np.searchsorted(self.fb.LEADS, 24), :, 0] -= 1.5 * self.fb.CAP[0]
        base[1, np.searchsorted(self.fb.LEADS, 6), :, 1] += 1.5 * self.fb.CAP[1]
        base[2:] += 100
        initial = self.initial[sites].copy()
        initial[-1, 0] = np.nan
        cases = self.fb.Cases(times, base, np.full_like(base, np.nan))
        result = self.online.errors(cases, np.asarray(now), sites, initial)
        expected = np.zeros((len(sites), len(self.online.OFFSETS), size), np.float32)
        expected[:-1, self.online.OFFSETS.index(24), 0] = 1
        expected[:, self.online.OFFSETS.index(6), 1] = -1
        np.testing.assert_array_equal(result, expected.reshape(len(sites), -1))
        batch = self.online.errors(cases, np.array([[now - 24], [now]]), sites, np.stack([initial, initial]))
        np.testing.assert_array_equal(batch[1], result)
        self.assertFalse(batch[0].any())
        cases.issue = times[:0]
        self.assertFalse(self.online.errors(cases, np.asarray(now), sites, initial).any())
        self.data.initial = None
        self.assertIsNone(self.online.sample(self.now, self.data, self.points))

    def test_daily_cache_invalidates_with_release_and_day(self) -> None:
        training = Mock(return_value=self.weights)
        with TemporaryDirectory() as directory:

            def invoke(day: int, version: str) -> None:
                self.online.daily_network(day, self.data, self.points, version, Path(directory), training)

            invoke(self.now, "a")
            invoke(self.now, "a")
            training.assert_called_once()
            invoke(self.now, "b")
            invoke(self.now + 24, "b")
            self.assertEqual(training.call_count, 3)
            for p in Path(directory).glob("*.bin"):
                p.write_bytes(b"corrupt")
            invoke(self.now + 24, "b")
            self.assertEqual(training.call_count, 4)

    def test_only_improving_fields_and_no_future_truth(self) -> None:
        def gate() -> object:
            return self.online.gate(
                self.fit.Network.load(self.weights),
                self.now,
                self.data,
                self.initial,
                self.points,
                self.projection,
                self.model,
            )

        self.data.actual[self.data.valid > self.now] = 0
        update = gate()
        self.data.actual[self.data.valid > self.now] = 200
        self.assertEqual(update.info, gate().info)
        self.assertFalse(update.allowed[4:].any())
        self.assertTrue(update.allowed[1, 0])
        self.assertFalse(update.allowed[:, 1:].any())
        self.assertFalse(update.allowed[0].any())
        self.data.actual[..., 0] -= 3
        self.assertFalse(gate().allowed.any())
        self.model.attach(update)
        field = np.zeros((len(self.points), 18), np.float32)
        field[:, self.fb.FIELDS] = self.online.CENTER
        changed = self.model.apply(field, 1, self.projection)
        np.testing.assert_array_equal(field, self.model.apply(field, 0, self.projection))
        self.assertTrue((changed[:, 0] > field[:, 0]).all())
        self.assertLessEqual((changed[:, 0] - field[:, 0]).max(), self.fb.CAP[0])

    def test_fallback_keeps_local_adjustments(self) -> None:
        baseline = self.model.shifts.copy()
        with (
            TemporaryDirectory() as directory,
            patch.object(self.fit, "remote", side_effect=subprocess.TimeoutExpired("ssh", 40)),
        ):
            update = self.online.optional(
                "trainer",
                self.now,
                self.data,
                self.initial,
                self.points,
                self.projection,
                self.model,
                "testing",
                Path(directory),
            )
            self.assertIsNone(update)
            self.model.attach(update)
            np.testing.assert_array_equal(baseline, self.model.shifts)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_daily_approval_applies_to_only_one_national_release(self) -> None:
        with (
            patch.object(self.fb, "NATIONAL", True),
            patch.dict(os.environ, {"WX_PLAINS_DAILY_HOST": "trainer", "WX_PLAINS_DAILY_VERSION": "r1"}),
        ):
            self.assertEqual(self.fb.daily_host("r1"), "trainer")
            self.assertIsNone(self.fb.daily_host("r2"))
            with patch.object(self.fb, "NATIONAL", False):
                self.assertIsNone(self.fb.daily_host("r1"))
            del os.environ["WX_PLAINS_DAILY_VERSION"]
            self.assertIsNone(self.fb.daily_host("r1"))

    def test_streamed_history_matches_the_original_across_block_boundaries(self) -> None:
        from pipeline.plains import verify_online

        first = self.now - self.fb.DAYS * 24
        ids = np.arange(2)
        blocks = []
        for t in range(first, self.now + 100, 24):
            field = np.zeros((24, len(self.fb.LEADS) + 1, len(ids), 18), np.float32)
            field[..., 0] = np.arange(t, t + 24)[:, None, None]
            blocks.append((t, t + 24, field))
        stamps = self.now + np.array([0, 23, 24, 73])

        def reports(start: int, end: int) -> np.ndarray:
            values = np.arange(start, end + 1, dtype=np.float32)
            return np.broadcast_to(values[:, None, None], (len(values), len(ids), 9))

        with (
            patch.object(verify_online, "surface_history", side_effect=reports),
            patch.object(self.fb, "truth", side_effect=lambda x: x),
        ):
            stream = verify_online.histories(iter(blocks), stamps, ids)
            for now, (history, initial, current, target) in zip(stamps, stream, strict=True):
                earlier, *rest = verify_online.window(blocks, int(now), ids)
                np.testing.assert_array_equal(history.issue, earlier.issue)
                np.testing.assert_array_equal(history.base, earlier.base)
                np.testing.assert_array_equal(history.actual, earlier.actual)
                self.assertTrue(np.isnan(history.actual[history.valid > now]).all())
                for row, before in zip((initial, current, target), rest, strict=True):
                    np.testing.assert_array_equal(row, before)
            with self.assertRaisesRegex(ValueError, "Missing"):
                list(verify_online.histories(iter(blocks[1:]), stamps, ids))
            with self.assertRaisesRegex(ValueError, "Missing"):
                list(verify_online.histories(iter(blocks[:2]), stamps, ids))

    def test_replay_applies_short_term_adjustment_once_to_both_sides(self) -> None:
        from pipeline.plains import immediate, train_immediate, verify_feedback

        meta = dict.fromkeys(("inventory", "members", "terrain", "softness", "projection", "calibration", "ids"))
        model = Mock(info={"selection": {**meta, "end": 9}})
        archive = Mock(meta=meta, start=10, end=14)
        f = np.zeros((2, len(self.fb.LEADS) + 1, 2, 18), np.float16)
        f[..., 0] = 40
        archive.blocks.return_value = [(10, 12, f), (12, 14, f)]
        delta = np.zeros((2, len(immediate.KNOTS), 2, 5), np.float32)
        delta[..., 0] = 1
        model.predict.return_value = delta
        rows = [(np.arange(i, i + 2), None, None) for i in (0, 2)]
        with (
            patch.object(train_immediate, "cases", return_value=rows) as cases,
            patch.object(verify_feedback, "locations", return_value=(None, None)),
            patch.object(verify_feedback.Layout, "make", return_value=Mock(weights=eye(2, format="csr"))),
        ):
            blocks = list(verify_feedback.recent_blocks(archive, model))
            self.assertFalse(cases.call_args.kwargs["targets"])
            self.assertEqual([(a, b) for a, b, _ in blocks], [(10, 12), (12, 14)])
            for _, _, values in blocks:
                self.assertTrue((values[:, 0, :, 0] == 40).all())
                self.assertTrue((values[:, 1, :, 0] == 41).all())
                self.assertTrue((values[:, -1, :, 0] == 40).all())
            self.assertTrue((f[..., 0] == 40).all())
            model.info["selection"]["end"] = 11
            with self.assertRaisesRegex(ValueError, "overlapping"):
                list(verify_feedback.recent_blocks(archive, model))

    def test_invalid_responses(self) -> None:
        for payload in (
            b"",
            self.weights + b"x",
            np.full(self.fit.SIZE, np.nan, self.fit.WIRE).tobytes(),
        ):
            with self.assertRaises(ValueError):
                self.fit.Network.load(payload)
        with self.assertRaises(ValueError):
            self.fit.remote("-oOption", np.array([]))
