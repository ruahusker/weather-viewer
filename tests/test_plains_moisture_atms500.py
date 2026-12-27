"""Regression checks for the optional ATMS correction in maps and columns."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from pipeline import atms_feed
from pipeline.plains import atms_adjust as model
from pipeline.plains import atms_columns as sensor
from pipeline.plains import humidity500 as humidity
from scripts.fart_moisture import humidity_fit


class Beams(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.issue = datetime(2026, 12, 27, 8, tzinfo=UTC)
        self.when = self.issue - timedelta(hours=1)
        self.path = self.root / atms_feed.filename("n20", self.when)
        filename = (
            "_j01_d20261227_t0706216_e0706533_b47187_c20261227074535622000_oebc_ops.h5"
        )
        self.entry = {
            "begin": "2026-12-27T07:06:21.600000+00:00",
            "end": "2026-12-27T07:06:53.300000+00:00",
            "received": "2026-12-27T07:46:26+00:00",
            "local_receipt": self.issue.isoformat(),
            "sdr": "SATMS" + filename,
            "geo": "GATMO" + filename,
            "points": 4,
            "sha256": ["a" * 64, "b" * 64],
        }
        self.meta = {
            "channels": [18, 19, 20, 21, 22],
            "columns": sensor.COLUMNS,
            "satellite": "n20",
            "start": self.when.isoformat(),
            "end": self.issue.isoformat(),
            "updated": (self.issue + timedelta(minutes=1)).isoformat(),
            "files": [self.entry],
        }
        self.points = np.array(
            [
                [0, i, 1, 35 + 0.01 * i, -96, 31, 238, 239, 242, 243, 244]
                for i in range(4)
            ],
            "f",
        )

    def load(self) -> tuple[list, dict]:
        np.savez(self.path, points=self.points, meta=json.dumps(self.meta))
        return sensor.available(self.root, self.issue)

    def test_cutoff_is_inclusive_and_checks_actual_receipt(self) -> None:
        passes, receipt = self.load()
        self.assertEqual(len(passes), 1)
        self.assertEqual(receipt[self.path.name][0], self.entry)
        self.entry["local_receipt"] = (
            self.issue + timedelta(microseconds=1)
        ).isoformat()
        self.assertEqual(self.load(), ([], {}))

    def test_support_and_terrain(self) -> None:
        passes, _ = self.load()
        pos = np.array([[-96, 35, 0], [-96, 35, 3600], [-105, 40, 0]])
        air = np.zeros((3, 8, 5), "f")
        air[..., 4] = [900, 1450, 3000, 5350, 7250, 9300, 10400, 11700]
        air[:, 2, 2] = 45
        # The 700 hPa wind is blocked at the mountain station. Use available
        # higher-level flow there. No beam reaches the remote station.
        obs = sensor.upstream(passes, pos, air, 3)
        np.testing.assert_array_equal(obs[:, 0], [0, 1, 0])
        np.testing.assert_array_equal(obs[1, 6:11], self.points[0, 6:11])
        self.assertEqual(obs[1, 5], 4)
        self.assertFalse(sensor.available(self.root, self.issue + 8 * sensor.HOUR)[0])

    def test_invalid_file_is_omitted(self) -> None:
        with self.assertLogs(sensor.LOG, "WARNING"):
            self.points[0, 6] = 350
            self.assertEqual(self.load(), ([], {}))
            self.points[0, 6] = 238
            self.entry["geo"] = self.entry["geo"].replace("b47187", "b47188")
            self.assertEqual(self.load(), ([], {}))
            self.path.write_bytes(b"torn")
            self.assertEqual(sensor.available(self.root, self.issue), ([], {}))

    def test_granule_time_cannot_be_backdated(self) -> None:
        self.entry["begin"] = "2026-12-27T07:06:17+00:00"
        with self.assertLogs(sensor.LOG, "WARNING"):
            self.assertEqual(self.load(), ([], {}))


class Projection(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(219)
        self.air = np.zeros((12, 88, 8, 5), "f")
        self.air[..., 4] = [900, 1450, 3000, 5350, 7250, 9300, 10400, 11700]
        self.air[..., 0] = rng.uniform(-42, 15, self.air.shape[:-1])
        self.air[..., 1] = self.air[..., 0] - rng.uniform(0, 40, self.air.shape[:-1])
        self.air[..., 2:4] = rng.normal(0, 21, self.air[..., 2:4].shape)
        self.obs = rng.uniform(0, 5, (12, 88, 20)).astype("f")
        self.obs[..., 0] = 1
        self.obs[..., 6:11] = rng.uniform(210, 271, self.obs[..., 6:11].shape)
        self.obs[:, ::2] = 0
        self.pos = rng.uniform(0, 100, (88, 3))
        self.pos[:, 2] = rng.uniform(0, 6100, 88)
        self.issue = np.arange(500004, 500016)
        self.lead = (-self.issue - 2) % 12 + 2

    def test_exact_predictors_of_locked_study(self) -> None:
        args = (self.air, self.pos, self.issue, self.lead, self.obs)
        x, h, ok = model.design(*args)
        frozen = humidity_fit.predictors(*args)
        expected, valid = humidity_fit.design(frozen, True, True)
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_array_equal(h, frozen.reference)
        np.testing.assert_array_equal(ok, valid)

    def test_missing_observations_and_above_ground_only(self) -> None:
        params = np.zeros(93)
        params[0] = 8.0
        correction = model.Regression(np.zeros(92), np.ones(92), params)
        change = correction.delta(self.air, self.pos, self.issue, self.lead, self.obs)
        self.assertFalse(change[:, ::2].any())
        self.assertFalse(change[:, self.pos[:, 2] >= 5350].any())
        self.assertGreater(np.count_nonzero(change), 20)
        self.assertLessEqual(np.max(abs(change)), 5.001)

    def test_mapped_and_point_readers_share_identical_storage(self) -> None:
        rng = np.random.default_rng(912)
        indices = rng.choice(88, 13, replace=False)
        w = rng.normal(0.07, 0.04, 13).astype("f")
        grid = csr_matrix((w, indices, [0, 13]), shape=(1, 88))
        projection = np.concatenate([indices, w]).astype("f")
        d = rng.uniform(-5, 5, 88).astype("f")
        for issue in self.issue:
            corr = humidity.Correction(humidity.timing(issue), d)
            restored = humidity.Correction.unpack(
                json.loads(json.dumps(corr.pack())), issue
            )
            point = restored.point(projection, 0, 85)
            self.assertFalse(point[17:].any())
            self.assertEqual(point[0], 0.0)
            self.assertEqual(point[corr.lead], (grid @ d)[0])
            for h in range(18):
                shift = corr.station(h)
                self.assertEqual(point[h], 0.0 if shift is None else (grid @ shift)[0])
                self.assertEqual(point[h], restored.point(projection, h, h + 1)[0])
            with self.assertRaises(ValueError):
                humidity.Correction.unpack(corr.pack(), issue + 1)

    def test_clipping_and_physical_mask(self) -> None:
        a = self.air[0, :6].copy()
        ground = np.zeros((len(a), 6), "f")
        ground[:, 0] = 900
        ground[0, 0] = 500
        ground[1, 5] = 5550
        a[:, 3, 0] = -18.0
        a[:, 3, 1] = [-35, -26, -16, -25, -19, -10]
        original = a.copy()
        humidity.apply(ground, a, np.array([4, 3, 0, -9, 12, -4], "f"))
        np.testing.assert_array_equal(a[:, 3, 1], [-35, -26, -16, -30, -18, -10])
        original[:, 3, 1] = a[:, 3, 1]
        np.testing.assert_array_equal(a, original)

    def test_release_and_weights_are_pinned(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "atms.npz"
            np.savez(path, theta=np.zeros(93))
            with self.assertRaises(ValueError):
                model.Regression.load(path)
        with self.assertRaises(ValueError):
            model.validate({}, model.PARENT, {"atms.npz": "f" * 64})
        with self.assertRaises(ValueError):
            humidity.Correction(3, np.full(88, 6, "f"))

    def test_model_inputs_remain_unadjusted_between_levels(self) -> None:
        from types import SimpleNamespace

        from pipeline.plains import columns

        # Exercise both the point and vectorized map paths. A learned
        # residual could otherwise spread a local moisture change into wind.
        for n in (3, 600):
            g = np.broadcast_to(np.array([970, 12, 5, 1, 2, 200], "f"), (n, 6)).copy()
            air = np.resize(self.air, (n, 8, 5)).astype("f")
            air[:, 3, 1] = air[:, 3, 0] - 10.0
            t = np.arange(n) + 500010
            expected = columns.predictors(g, air, t)
            old = air[:, 3, 1].copy()
            new = air.copy()
            new[:, 3, 1] += 4.0
            self.assertFalse(np.array_equal(columns.predictors(g, new, t), expected))

            def residual(x: np.ndarray, target: np.ndarray = expected) -> np.ndarray:
                np.testing.assert_array_equal(x, target)
                return np.zeros((len(x), len(columns.MIDDLE), 4), "f")

            model = SimpleNamespace(estimate=residual)
            before = columns.Interpolator.profile(model, g, air, t)
            after = columns.Interpolator.profile(model, g, new, t, original_dew500=old)
            k = int(np.flatnonzero(columns.PRESSURES == 500)[0])
            np.testing.assert_array_equal(after[:, k, 1], old + 4.0)
            outside = (columns.PRESSURES <= 400) | (columns.PRESSURES >= 700)
            np.testing.assert_array_equal(before[:, outside], after[:, outside])
            np.testing.assert_array_equal(
                before[..., [0, 2, 3, 4]], after[..., [0, 2, 3, 4]]
            )


class Flight(unittest.TestCase):
    def test_each_measured_station_has_the_same_weight(self) -> None:
        from scripts.fart_moisture.humidity_flight import score

        target = np.array([0.0, 0.0, np.nan])
        forecasts = np.zeros((4, 3, 3))
        forecasts[:, 0, 0] = 2
        forecasts[:, 1, 0] = 10
        forecasts[:, 0, 1] = 7
        forecasts[:, 1, 1] = 5
        valid = np.zeros((4, 3), bool)
        valid[:, 0] = True
        valid[0, 1] = True
        summary = score(target, forecasts, valid)
        self.assertEqual(summary["n"], 5)
        self.assertEqual(summary["sites"], 2)
        self.assertEqual(summary["mae"], [6.0, 6.0, 0.0])
        self.assertEqual(summary["better"], [2, 2])
        valid[2, -1] = True
        with self.assertRaises(ValueError):
            score(target, forecasts, valid)

    def test_coverage_and_large_losses_prevent_rollout(self) -> None:
        from pipeline.plains.products import rh
        from scripts.fart_moisture.humidity_flight import STAMPS, evaluate

        shape = (len(STAMPS), 77)
        ids = list(range(77))
        pos = {"ids": ids, "coordinates": np.zeros((88, 3))}
        y = np.zeros((88, 8, 5), "f")
        y[:, 3] = [-22.0, -30.0, 10.0, -4.0, 5100.0]
        dew = np.full((*shape, 3), -30.0)
        dew[..., 2] = -29.9
        sample = {
            "humidity": np.full_like(dew, rh(np.array([-22.0]), np.array([-30.0]))[0]),
            "dew": dew,
            "eligible": np.ones(shape, bool),
            "use": np.ones(shape, bool),
        }
        self.assertTrue(evaluate(y, pos, sample)["passed"])
        sample["humidity"][..., 2] += 1
        self.assertFalse(evaluate(y, pos, sample)["passed"])
        sample["humidity"][..., 2] -= 1
        sample["eligible"][:, 29:] = False
        self.assertFalse(evaluate(y, pos, sample)["passed"])
