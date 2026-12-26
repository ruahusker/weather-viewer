"""Regression checks for mixed-duration FART releases and time-series storage."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.plains import companions, compressed, pointio, products, profiles, render_hours
from pipeline.plains.forecast import constrain
from pipeline.plains.grids import validate
from pipeline.plains.layer_calibration import TARGETS, WIDTH, LayerCalibration, clock
from pipeline.plains.long_range import join_profiles, offset, transition
from pipeline.plains.records import basis


class PeriodTests(unittest.TestCase):
    def test_tail_reserves_writable_memory_and_ignores_cache(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(render_hours.tail_memory_available(root))
            (root / "memory.high").write_text(str(14 << 30))
            for gib, available in [(10, True), (11, False)]:
                (root / "memory.stat").write_text(
                    f"anon {gib << 30}\nfile {6 << 30}\nshmem {300 << 20}\nkernel {95 << 20}\n"
                )
                self.assertEqual(render_hours.tail_memory_available(root), available)
            (root / "memory.high").write_text("max")
            self.assertTrue(render_hours.tail_memory_available(root))

    def test_tail_waits_under_memory_pressure(self) -> None:
        pool = render_hours.RenderHours(Path("."), None, 0, lambda _: None, None)
        pool.limit, pool.tail_limit = 2, 3
        pool.active = {1: 61, 2: 62}
        with (
            patch.object(render_hours, "HORIZON", 60),
            patch.object(render_hours, "tail_memory_available", return_value=False),
            patch.object(pool, "_collect", side_effect=lambda: pool.active.pop(1)) as collect,
        ):
            pool.wait_for_slot(63)
            collect.assert_called_once()
            self.assertEqual(pool.active, {2: 62})

    def test_profile_time_scale_follows_the_run(self) -> None:
        weights = np.zeros((8, WIDTH, TARGETS), np.float32)
        with TemporaryDirectory() as d:
            folder = Path(d)
            LayerCalibration(weights, np.ones((8, 3), np.float32), {}).save(folder / "layers.npz")
            for duration, trained in ((48, 48), (60, 60), (84, 60)):
                layer = profiles._calibration(folder, duration)
                self.assertEqual(layer.horizon, trained)
                leads = np.array([0, trained // 2, trained])
                t = clock(499300 + leads, leads, layer.horizon)
                np.testing.assert_array_equal(t[:, 2], [-1, 0, 1])

    def test_render_capacity_after_specialists(self) -> None:
        with (
            patch.object(render_hours, "tail_memory_available", return_value=True),
            patch.object(render_hours, "NATIONAL", True),
            patch.object(render_hours, "HORIZON", 60),
            patch.dict("os.environ", WX_PLAINS_WORKERS="2", WX_PLAINS_TAIL_WORKERS="3"),
            patch("os.fork", side_effect=[151, 152, 153, 154, 155, 156]),
        ):
            pool = render_hours.RenderHours(Path("."), None, 0, lambda _: None, None)
            with patch.object(pool, "_collect", side_effect=lambda: pool.active.pop(min(pool.active))) as done:
                for h in (58, 59, 60, 61):
                    pool.submit(h, None, None, None)
                self.assertEqual(list(pool.active.values()), [60, 61])
                for h in (62, 63):
                    pool.submit(h, None, None, None)
                self.assertEqual(list(pool.active.values()), [61, 62, 63])
                self.assertEqual(done.call_count, 3)
                # Reserve capacity before the parent builds another large frame.
                pool.wait_for_slot(64)
                self.assertEqual(list(pool.active.values()), [62, 63])
                pool.wait_for_slot(64)
                self.assertEqual(done.call_count, 4)
            with patch.dict("os.environ", WX_PLAINS_TAIL_WORKERS="6"), self.assertRaises(ValueError):
                render_hours.RenderHours(Path("."), None, 0, lambda _: None, None)

    def test_repeated_clock(self) -> None:
        for dtype in (np.int64, np.float32):
            stamp = np.full(65536, 499300, dtype=dtype)
            mixed = stamp.copy()
            mixed[-1] += 1
            self.assertEqual(basis(stamp).shape, (65536, 19))
            np.testing.assert_array_equal(basis(stamp)[:-1], basis(mixed)[:-1])
            self.assertFalse(np.array_equal(basis(mixed)[-1], basis(mixed)[0]))

    def test_original_and_extended(self) -> None:
        for duration in (48, 60, 84):
            for key in (
                "temp_2m",
                "precip_24h",
                "temp_2m_p10",
                "rh_500mb",
                "cape",
                "kuchera_total",
            ):
                self.assertEqual(products.last_hour(key, duration), duration)
            for key in (
                "prob_ice",
                "echo_35dbz",
                "gust_p90",
                "wind_speed_p90",
                "precip_phase",
                "ceil",
            ):
                self.assertEqual(products.last_hour(key, duration), min(duration, 60))
        for key in products.EVOLVING_RADAR:
            self.assertEqual(products.last_hour(key, 84), 3)
            self.assertEqual(products.last_hour(key, 84, evolving=True), 12)
        for key in ("lightning", "cloud_ir", "hail", "vil", "echo_tops"):
            self.assertEqual(products.last_hour(key, 84, evolving=True), 3)
        self.assertEqual(products.last_hour("observed_altimeter_change_3h", 84), 0)
        validate("2026122400", "temp_2m", 84, horizon=84)
        for h, end in ((84, 60), (85, 84), (-1, 84), (48, 85)):
            with self.assertRaises(ValueError):
                validate("2026122400", "temp_2m", h, horizon=end)

    def test_overlap(self) -> None:
        weather = np.zeros((3, 18), "f")
        weather[:, 0] = 15
        weather[:, 1] = 14
        weather[:, 10:12] = [0.5, 0.4]
        weather = constrain(weather)
        old = weather.copy()
        old[:, 0] = 35
        old[:, 6] = -7
        change = offset(old, weather)
        self.assertEqual(change[0, 0], 5)
        self.assertEqual(change[0, 6], -3)
        for h in range(61, 85):
            modified = transition(weather.copy(), change, h)
            self.assertAlmostEqual(
                float(modified[0, 0]), 15 + 5 * (max(0, 66 - h) / 6) ** 2, places=5
            )
            np.testing.assert_array_equal(modified[:, 9:], weather[:, 9:])
        with self.assertRaises(ValueError):
            transition(weather.copy(), change, 60)

    def test_balloon_anchors_and_hourly_interpolation_at_every_issue_time(self) -> None:
        early = np.ones((61, 13, 8, 5), np.float32)
        late = np.ones((25, 13, 8, 5), np.float32) * 9
        early[..., 1] -= 2
        late[..., 1] -= 4
        early.flags.writeable = late.flags.writeable = False
        for now in range(24):
            air, (left, right) = join_profiles(early, late, now)
            self.assertEqual((now + right) % 12, 0)
            self.assertTrue(55 <= left <= 60 < right <= 72)
            self.assertTrue(6 <= right - left <= 12)
            self.assertEqual(air.shape, (85, 13, 8, 5))
            self.assertEqual(air.dtype, np.float32)
            np.testing.assert_array_equal(air[: left + 1], early[: left + 1])
            np.testing.assert_array_equal(air[right:], late[right - 60 :])
            self.assertTrue((air[..., 1] <= air[..., 0]).all())
            for h in range(left + 1, right):
                self.assertNotEqual((now + h) % 12, 0)
                self.assertAlmostEqual(float(air[h, 0, 0, 0]), 1 + 8 * (h - left) / (right - left), places=5)
        for a, b in ((early[:-1], late), (early, late[1:]), (early, late[:, :-1])):
            with self.assertRaises(ValueError):
                join_profiles(a, b, 0)

    def test_map_pressure_join_equals_single_hour_and_full_sounding(self) -> None:
        projection = csr_matrix(np.full((1, 13), 1 / 13, np.float32))
        early = np.zeros((61, 13, 8, 5), np.float32)
        early[..., 4] = [820, 1480, 3120, 5480, 7050, 9380, 10380, 12200]
        early[..., 0] = [12, 11, -2, -17, -29, -35, -51, -55]
        early[..., 1] = early[..., 0] - 5
        late = early[:25] + np.array([2, 1, 7, -4, 28], np.float32)
        weights = np.zeros((8, WIDTH, TARGETS), np.float32)
        weights[:, 0] = [0.7, 1, 2, 1, 2, 1, 4]
        adjustment = LayerCalibration(weights, np.ones((8, 3), np.float32), {}, 60)
        surface = np.array([[62, 57, -5, 6, 10, 15, 10]], np.float32)
        for cycle in (0, 3, 11):
            run = f"19700101{cycle:02}"
            raw, join = join_profiles(early, late, cycle)
            left, right = join
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                writer = profiles.Columns(
                    folder, Mock(), projection, np.array([550], np.float32),
                    raw, adjustment, horizon=84, profile_join=join,
                )
                mapped, grounds = [], []
                for h, row in enumerate(raw):
                    upper = (projection @ row.reshape(13, -1)).reshape(1, 8, 5)
                    grounds.append(writer.prepare(h + cycle, surface, upper)[0])
                    mapped.append(upper[0])
                writer.finish()
                self.assertIsNone(writer._residual)
                self.assertEqual(adjustment.info, {})
                expected = np.linspace(mapped[left], mapped[right], right - left + 1)
                np.testing.assert_allclose(mapped[left : right + 1], expected, atol=0.003)
                reader = SimpleNamespace(
                    folder=folder, run=run, horizon=84, cells=1,
                    profile_components={"layers.npz": (folder / "layers.npz").stat().st_size},
                )
                model = Mock()
                model.profile.side_effect = lambda g, x, t: x
                with patch.object(profiles, "_model", return_value=model):
                    for a, b in ((0, 85), (60, 61), (61, 62), (left + 1, right), (right, 85)):
                        reader.ready = b - 1
                        ground, values = profiles.column_range(reader, 0, a, b)
                        np.testing.assert_allclose(values, mapped[a:b], atol=1e-4)
                        np.testing.assert_allclose(ground, grounds[a:b], atol=1e-4)

    def test_rolling_totals_cross_join(self) -> None:
        derive = products.Derive(np.zeros(4, "f"))
        forecast = np.zeros((4, 18), "f")
        forecast[:, :2] = [31, 30]
        forecast[:, 10:12] = [0.5, 0.02]
        for h in range(85):
            if h == 61:
                forecast[:, 11] = 0.04
            fields = derive.surface(h, forecast.copy()).fields
            if h >= 61:
                self.assertAlmostEqual(
                    float(fields["precip_total"][0]), 0.60 + (h - 60) * 0.02, places=5
                )
                self.assertAlmostEqual(
                    float(fields["precip_24h"][0]), 0.24 + (h - 60) * 0.01, places=5
                )

    def test_compressed_block_audit(self) -> None:
        with TemporaryDirectory() as tmp:
            n = compressed.BLOCK * 3 + 21
            store = compressed.Storage(Path(tmp), n, 84)
            hours = [0, 1, 60, 61, 84]
            rng = np.random.default_rng(42)
            values = rng.integers(-32768, 32768, size=(len(hours), n), dtype="<i2")
            for k in (2, 1, 3, 4, 0):
                store.write("temperature", hours[k], values[k])
            for packed in (False, True):
                if packed:
                    store.finalize("temperature", hours)
                actual = np.hstack(
                    [store.stripe("temperature", hours, i, i + 2) for i in (0, 2)]
                )
                np.testing.assert_array_equal(actual, values)
                np.testing.assert_array_equal(store.read("temperature", 84), values[-1])
                np.testing.assert_array_equal(
                    store.series("temperature", hours, n - 1), values[:, -1]
                )
                for cell in (0, compressed.BLOCK - 1, compressed.BLOCK, n - 1):
                    np.testing.assert_array_equal(
                        store.series("temperature", [84, 0, 61, 0], cell), values[[4, 0, 3, 0], cell]
                    )
                    with self.assertRaises(ValueError):
                        store.series("temperature", [83], cell)
                    with self.assertRaises(ValueError):
                        store.series("temperature", [85], cell)
                with self.assertRaises(ValueError):
                    store.stripe("temperature", [83], 2, 4)
            path = store.path("temperature")
            with path.open("r+b") as f:
                f.truncate(path.stat().st_size - 1)
            with self.assertRaises(ValueError):
                store.series("temperature", [84], n - 1)
            with self.assertRaises(ValueError):
                compressed.Storage(Path(tmp), n, 85)

    def test_strided_point_reads_during_growth(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "point"
            for channels, dtype in ((3, "<u2"), (6, "<f4")):
                data = np.arange(85 * 23 * channels, dtype=dtype).reshape(85, 23, channels)
                data[:13].tofile(path)
                args = path, 23, 22
                def read(a: int, b: int) -> np.ndarray:
                    return pointio.point_rows(*args, range(a, b), channels, dtype)

                first = read(0, 13)
                np.testing.assert_array_equal(first, data[:13, 22])
                with self.assertRaises(ValueError):
                    read(13, 14)
                with path.open("ab") as out:
                    data[13:].tofile(out)
                np.testing.assert_array_equal(read(0, 13), first)
                np.testing.assert_array_equal(read(60, 85), data[60:, 22])
                self.assertTrue(read(84, 85).flags.writeable)

    def test_frozen_payload(self) -> None:
        with TemporaryDirectory() as tmp, patch.object(companions, "ROOT", Path(tmp)):
            base = Path(tmp) / "releases" / "parent"
            base.mkdir(parents=True)
            (base / "manifest.json").write_text("{}")
            stage = Path(tmp) / "trial"
            stage.mkdir()
            files = {}
            for name in companions.EXTRA_FILES["storm"]:
                (stage / name).write_text(name)
                files[name] = companions.digest(stage / name)
            report = {
                "approved": True,
                "last_valid": 10,
                "leads": list(range(1, 13)),
                "files": files,
                "parent": companions.digest(base / "manifest.json"),
            }
            (stage / "verification.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                companions.package(stage, "storm", base, "fart-trial", 10)
            key = companions.package(stage, "storm", base, "fart-trial", 11)
            path = base.parent / "fart-trial"
            self.assertEqual(companions.check(path, "storm", base, key, 11)[1], report)
            (path / "cutoffs.npy").write_text("changed")
            with self.assertRaises(ValueError):
                companions.check(path, "storm", base, key, 11)
