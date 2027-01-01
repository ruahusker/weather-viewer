"""Observation-only Pacific candidate tests. No external feed or live state writes."""

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_atms as atms
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_obs as marine
from pipeline.plains import pacific_refl as pac
from pipeline.plains.marine_interpolation import pacific_distance
from scripts.r37_marine_comparison import low_location


class CoverageTest(unittest.TestCase):
    def test_coast_and_protected_cells(self):
        shape = (10, 24)
        lon = np.linspace(-130, -112, shape[1])[None].repeat(shape[0], 0)
        lat = np.full(shape, 35)
        elev = np.zeros(shape)
        elev[:, 18] = 10
        protected = np.zeros(shape, bool)
        protected[0, 0] = True
        active = np.ones(shape, bool)
        active[1, 1] = False
        d = pacific_distance(active, elev, protected, lon, lat)
        self.assertTrue(np.all(d[:, 18:] == 0))
        self.assertEqual(d[0, 0], 0)
        self.assertEqual(d[1, 1], 0)
        self.assertGreater(d[5, 14], 0)

    def test_empty_day_inventory_expires_before_new_cycle(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(atms, "listing", return_value=[]) as listing,
        ):
            stamp = datetime.now(UTC) - timedelta(minutes=1)
            args = Path(folder), "n20", stamp, "ATMS-SDR"
            atms.live_inventory(*args, stamp)
            atms.live_inventory(*args, stamp)
            self.assertEqual(listing.call_count, 1)
            atms.live_inventory(*args, stamp + timedelta(hours=1))
            self.assertEqual(listing.call_count, 2)

    def test_microwave_future_arrival_rejected(self):
        stamp = datetime(2027, 1, 1, 8, tzinfo=UTC)
        t = stamp - timedelta(hours=1)
        pts = np.zeros((1, 10))
        pts[0, 2:4] = 35, -120
        pts[0, 5:] = 234
        self.assertFalse(
            atms.grid_atms_granules(
                stamp, [(t, stamp + timedelta(seconds=1), pts)]
            ).any()
        )
        self.assertTrue(atms.grid_atms_granules(stamp, [(t, stamp, pts)]).any())


class ObservationTest(unittest.TestCase):
    def test_reports_require_two_valid_clocks_and_withholds(self):
        rows = np.zeros(6, dtype=marine.DTYPE)
        rows["station"] = ["46002", "46002", "46011", "46025", "46005", "46006"]
        rows["time"] = [8500, 9500, 9000, 8000, 9999, 2000]
        rows["received"] = [8600, 9550, 9120, 11000, 9900, 3000]
        self.assertEqual(marine.normalize_id("4600011"), "46011")
        self.assertEqual(marine.normalize_id("X1234"), "X1234")
        use = pa.latest(rows, 10000)
        self.assertEqual(list(use["station"]), ["46002"])
        self.assertEqual(use["time"][0], 9500)

    def test_network_anchor_excludes_future_missing_and_blind(self):
        hour = 500000
        epoch = hour * 3600
        rows = np.zeros(4, dtype=marine.DTYPE)
        rows["station"] = ["46002", "46002", "46011", "46005"]
        rows["time"] = epoch - np.array([3600, 3599, 4000, 4000])
        rows["received"] = [epoch, epoch, epoch, epoch + 1]
        rows["p"] = [1001.0, 1009.0, 1005.0, 1005.0]
        flow = np.zeros((9, 240, 384), np.uint8)
        x, anchor = cyclone.realtime_inputs(hour, rows, flow, flow[:6], flow[:6])
        self.assertEqual(int(np.isfinite(anchor[..., 0]).sum()), 1)
        self.assertEqual(float(anchor[0, 0, 0]), 1001.0)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape[:2], (1, len(marine.SITES)))

    def test_pressure_loss_excludes_absent_stations(self):
        anchor = np.full((1, 2, 3), np.nan, np.float32)
        anchor[0, 0] = [1012.0, 3.0, 4.0]
        forecasts = np.broadcast_to(anchor[:, :, None, :], (1, 2, 18, 3)).copy()
        forecasts[0, 0, :3, 0] = 1004.0
        x, delta, deepening, _ = cyclone.targets(
            [(np.ones((1, 2, 3)), anchor, forecasts, np.array([1]))]
        )
        self.assertEqual(x.shape[0], 1)
        self.assertEqual(deepening.sum(), 3)
        self.assertAlmostEqual(float(delta[0, 0, 0]), -1.6, places=5)

    def test_track_proxy_uses_common_stations(self):
        a = np.array([1002.0, 1003.0, 1005.0, 1007.0, 1009.0, 1002.0])[None, :, None]
        b = a.copy()
        b[0, 5] = np.nan
        b[0, 0] = 1004.0
        result = low_location(a, b, a, np.c_[np.arange(6), np.zeros(6)])
        self.assertEqual(result["cases"], 1)
        self.assertEqual(result["r37"]["correct"], 1)
        self.assertEqual(result["r36c"]["correct"], 0)
        b[0, 1] = np.nan
        self.assertEqual(low_location(a, b, a, np.zeros((6, 2)))["cases"], 0)


class AtmosphereTest(unittest.TestCase):
    def test_motion_confidence_mask_and_height(self):
        state = np.zeros((27, 10, 20), np.float32)
        weight = np.zeros((10, 20), np.float32)
        weight[:, 10:] = 1.0
        flow = np.zeros((9, 10, 20), np.uint8)
        flow[:2] = 140
        np.testing.assert_array_equal(pa.flow_nudge(state, flow, weight), state)
        flow[8] = 255
        corrected = pa.flow_nudge(state, flow, weight)
        np.testing.assert_array_equal(corrected[:25], state[:25])
        np.testing.assert_array_equal(corrected[:, :, :10], state[:, :, :10])
        self.assertGreater(corrected[25, :, 10:].min(), 0.0)
        self.assertLessEqual(corrected.max(), 4.8)

    def test_prior_expires_and_cannot_replace_weather(self):
        state = np.zeros((27, 240, 384), np.float32)
        weight = np.ones(state.shape[1:], np.float32)
        weight[:90] = 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pa.save_cycle(path, 101, np.full_like(state, 100.0))
            self.assertFalse(pa.cycle(state, weight, 101, path)[1])
            self.assertFalse(pa.cycle(state, weight, 103, path)[1])
            analysis, used = pa.cycle(state, weight, 102, path)
            self.assertTrue(used)
            np.testing.assert_array_equal(analysis[:, :90], state[:, :90])
            np.testing.assert_array_equal(analysis[[1, 2, 5]], state[[1, 2, 5]])
            self.assertAlmostEqual(analysis[0, -1, 0], 2.1, places=5)
            np.savez(
                path / "r37-na3-101.npz",
                version="wrong",
                issue=101,
                valid=102,
                state=state,
            )
            self.assertFalse(pa.cycle(state, weight, 102, path)[1])
            (path / "r37-na3-101.npz").write_bytes(b"PK\x03\x04broken")
            self.assertFalse(pa.cycle(state, weight, 102, path)[1])
            with self.assertRaises(ValueError):
                pa.save_cycle(path, 102, np.full_like(state, np.nan))

    def test_marine_interpolation_abstains(self):
        class Grid:
            @staticmethod
            def latlon():
                return np.array([[35.0, 35.0]]), np.array([[-123.0, -123.0]])

        rows = np.zeros(1, dtype=marine.DTYPE)
        rows["lat"], rows["lon"] = 35.0, -123.0
        result = pa.interpolate(
            Grid(),
            np.array([[0.0, 1.0]]),
            rows,
            np.array([[-2.0, np.nan, 2.0]]),
            np.ones(1),
        )
        np.testing.assert_array_equal(result[:, :, 0], 0.0)
        np.testing.assert_array_equal(result[:, 0, 1], [-2.0, 0.0, 2.0])


class ReflectivityTest(unittest.TestCase):
    def test_condition_keeps_f00_protected_and_missing(self):
        c = np.zeros((31, 24, 32), np.float32)
        c[5:7] = 0.3
        w = np.ones(c.shape[1:], np.float32)
        w[:, :10] = 0
        np.testing.assert_array_equal(pac.condition(c, w, 4), c)
        c[20] = -0.9
        np.testing.assert_array_equal(pac.condition(c, w, 0), c)
        np.testing.assert_array_equal(pac.condition(c, w, 19), c)
        dry = pac.condition(c, w, 6)
        np.testing.assert_array_equal(dry[:, :, :10], c[:, :, :10])
        np.testing.assert_array_equal(dry[:5], c[:5])
        np.testing.assert_array_equal(dry[7:], c[7:])
        self.assertLess(dry[6, 10, 15], c[6, 10, 15])
        c[14:16] = 1.0
        c[20] = 0.9
        self.assertGreater(pac.condition(c, w, 6)[6, 10, 15], c[6, 10, 15])

    def test_final_map_protection_and_missing(self):
        orig = np.array([-32.0, 18.0, 25.0, np.nan, 11.0])
        incoming = np.array([12.0, 36.0, -32.0, 17.0, np.nan])
        result = pac.combine(orig, incoming, np.array([0.0, 0.5, 1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(result, [-32.0, 27.0, -32.0, np.nan, 11.0])


class PacificLiveTest(unittest.TestCase):
    def test_release_does_not_load_an_unpinned_network(self):
        from pipeline.plains.pacific_live import checked_checkpoint

        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "wrong.pt"
            weights.write_bytes(b"unreviewed")
            with self.assertRaisesRegex(ValueError, "Unexpected r37"):
                checked_checkpoint(weights)

    def test_obs_budget_expires_without_blocking_other_inputs(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("requests.Session.get") as fetch,
        ):
            result = marine.maritime(
                Path(folder), datetime.now(UTC), hours=30, budget_s=0.0
            )
            self.assertFalse(len(result))
            fetch.assert_not_called()

    def test_surface_modifies_only_the_selected_water_and_saves_control(self):
        from pipeline.plains.pacific_live import PacificCycle

        c = PacificCycle.__new__(PacificCycle)
        c.cells = np.array([0, 2])
        c.iy = np.array([0, 1])
        c.ix = np.array([0, 1])
        c.xy = np.array([c.iy, c.ix])
        c.w = np.array([1.0, 0.5])
        c.delta = np.ones((2, 5, 2, 2), np.float32)
        c.marine = None
        f = np.zeros((4, 14), np.float32)
        c.surface(1, f)
        np.testing.assert_allclose(f[:, 6], [1.0, 0.0, 0.5, 0.0])
        np.testing.assert_allclose(f[:, 2], [2.23693629, 0.0, 1.118468145, 0.0])
        np.testing.assert_array_equal(f[:, [0, 1, 5, 9, 10, 11, 12, 13]], 0.0)
        np.testing.assert_array_equal(c.previous[2], np.zeros((2, 3)))
        unchanged = f.copy()
        c.delta[1, 0] = np.nan
        with self.assertRaises(ValueError):
            c.surface(1, f)
        np.testing.assert_array_equal(unchanged, f)

    def test_western_tiles_keep_original_noise_wrap_and_overlap(self):
        import torch

        from pipeline.plains import refl_flow_v4 as flow

        class Sample:
            def eval(self):
                return self

            def sample(self, cond, scalar, z0, noise_scale, support):
                # Per-tile dependence on the complete halo, including the opposite edge.
                return 0.4 + z0 * 0.03 + z0.sum((2, 3), keepdim=True) * 0.003

        rng = np.random.default_rng(37)
        data = np.zeros((31, 80, 192), np.float32)
        data[5:7] = 0.8
        z = rng.normal(size=(80, 192)).astype(np.float32)
        sc = np.zeros(6, np.float32)
        region = np.zeros((80, 112), bool)
        region[5:73, :43] = True
        kwargs = {"tile": 48, "stride": 24, "halo": 8}
        with torch.inference_mode():
            complete, _ = flow.run_conus_tiles_v4(Sample(), data, sc, z, **kwargs)
            local, _ = flow.run_conus_tiles_v4(
                Sample(), data[:, :, :112], sc, z, region=region, **kwargs
            )
            np.testing.assert_array_equal(complete[:, :112][region], local[region])
            with self.assertRaises(ValueError):
                flow.run_conus_tiles_v4(Sample(), data, sc, z, region=region, **kwargs)

    def test_invalid_previous_packet_falls_back_before_production_work(self):
        from pipeline.plains.pacific_live import PacificCycle

        c = PacificCycle.__new__(PacificCycle)
        c.inputs = None
        with self.assertRaisesRegex(ValueError, "No r37 analysis"):
            c.initialize(None, None, None)
