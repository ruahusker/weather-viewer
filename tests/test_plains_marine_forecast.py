"""Physical and time-alignment checks for the offline mooring experiment."""

import unittest

import numpy as np
import torch

from pipeline.plains import marine_forecast as marine
from pipeline.plains import verify_marine
from pipeline.plains.marine_interpolation import offshore


class MarineForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sites = np.array([[46, -131], [42, -130], [51, -135], [47, -125]])
        self.data = np.zeros((2, marine.HISTORY, len(self.sites), 4), dtype="f")
        self.data[:, :, :, 0] = 1024 - np.arange(marine.HISTORY)[:, None]
        self.data[..., 1:] = [3, -4, 12]
        self.issue = np.array([501000, 501001])

    def test_history_feature_order_and_anchor(self) -> None:
        self.data[1, -1, 0, 0] = np.nan
        encoded, last = marine.history_features(self.data, self.issue)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertEqual(encoded.shape, (2, 4, marine.WIDTH))
        self.assertEqual(last[0, 0, 0], 998)
        self.assertEqual(encoded[1, 0, 8], 0)
        self.assertEqual(encoded[0, 0, 8], 1)
        self.assertAlmostEqual(encoded[0, 0, 16], 1 / 6)
        self.assertTrue(np.isnan(last[1, 0, 0]))
        with self.assertRaises(ValueError):
            marine.history_features(self.data[:, 1:], self.issue)

    def test_station_and_batch_alignment(self) -> None:
        x, _ = marine.history_features(self.data, self.issue)
        model = marine.MarineForecaster(self.sites).eval()
        permutation = [2, 1, 3, 0]
        other = marine.MarineForecaster(self.sites[permutation]).eval()
        for dst, src in zip(other.parameters(), model.parameters(), strict=True):
            dst.data.copy_(src.data)
        with torch.no_grad():
            result = model(torch.from_numpy(x))
            self.assertEqual(result.shape, (2, marine.LEADS, 4, 3))
            torch.testing.assert_close(other(torch.from_numpy(x[:, permutation])), result[:, :, permutation])
            torch.testing.assert_close(result[:1], model(torch.from_numpy(x[:1])))
        with self.assertRaises(ValueError):
            model(torch.from_numpy(x[:, :2]))

    def test_missing_observations_and_physical_limits(self) -> None:
        _, last = marine.history_features(self.data, self.issue)
        last[0, 2, 2] = np.nan
        last[1, 3, 0] = np.nan
        changes = np.zeros((2, marine.LEADS, 4, 3), "f")
        obs = marine.restore(changes, last)
        np.testing.assert_equal(obs[:, 0, 0], last[:, 0])
        self.assertTrue(np.isnan(obs[0, :, 2, 1:]).all())
        self.assertTrue(np.isfinite(obs[0, :, 2, 0]).all())
        self.assertTrue(np.isnan(obs[1, :, 3, 0]).all())
        changes[:] = 200
        high = marine.restore(changes, last)
        self.assertLessEqual(np.nanmax(np.linalg.norm(high[..., 1:], axis=-1)), 65.001)
        self.assertLessEqual(np.nanmax(high[..., 0]), 1060)
        changes[1, 3, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            marine.restore(changes, last)

    def test_location_weights(self) -> None:
        _, weights = marine.geometry(self.sites)
        np.testing.assert_allclose(weights[:8].sum(-1), 1)
        self.assertTrue(np.all(np.diag(weights) == 0))
        self.assertGreater(weights[8, 3], 0)
        self.assertLess(weights[12, 1], 0)
        with self.assertRaises(ValueError):
            marine.geometry(self.sites[:, ::-1])
        with self.assertRaises(ValueError):
            marine.geometry(self.sites[[1, 1, 2]])

    def test_only_ocean_near_reporting_buoys_changes(self) -> None:
        sites = np.array([[-100, 0], [0, 120], [150, 10], [35, 55]], float)
        points = np.array([[0, 0], [0, 0], [0, 0], [1100, 0]], float)
        coast = np.array([0, 22.5, 100, 100])
        background = np.tile([1020.0, 1, 2], (4, 1))
        observations = np.tile([986.0, 4, -3], (4, 1))
        result = offshore(sites, observations, points, coast, background)
        np.testing.assert_array_equal(result[[0, 3]], background[[0, 3]])
        np.testing.assert_allclose(result[1], (background[1] + observations[0]) / 2)
        np.testing.assert_allclose(result[2], observations[0])
        np.testing.assert_array_equal(background[:, 0], 1020)

    def test_invalid_pressure_cannot_invalidate_good_wind(self) -> None:
        sites = np.array([[-100, 0], [0, 120], [150, 10], [35, 55]], float)
        points = np.array([[0, 0]], float)
        coast = np.array([150])
        background = np.array([[1010., 1, 2]])
        raw = np.array([[987., 1, 3], [995, 10, 0], [500, -1, 2], [np.nan, 2, 3]])
        result = offshore(sites, raw, points, coast, background)
        self.assertEqual(result[0, 0], background[0, 0])
        self.assertFalse(np.array_equal(result[0, 1:], background[0, 1:]))
        raw[:, 0] = [991., 999., 992., 988.]
        raw[1:3, 1] = np.nan
        result = offshore(sites, raw, points, coast, background)
        np.testing.assert_array_equal(result[0, 1:], background[0, 1:])
        self.assertTrue(988 <= result[0, 0] <= 999)
        with self.assertRaises(ValueError):
            offshore(sites[[1, 1, 2, 3]], raw, points, coast, background)

    def test_pressure_scale_cannot_move_coast_or_wind(self) -> None:
        sites = np.array([[-200, 0], [0, 150], [150, 10], [100, 280]], float)
        reports = np.array([[978, 8, -2], [991, 2, 6], [1009, 4, 4], [1021, -3, 2]], float)
        locations = np.array([[0, 0], [40, 99], [670, 30]], float)
        distances = np.array([0, 105, 65], float)
        prior = np.tile([1012.0, 0.0, 0.0], (3, 1))
        args = (sites, reports, locations, distances, prior)
        original = offshore(*args)
        longer = offshore(*args, pressure_radius_km=620)
        np.testing.assert_array_equal(longer[[0, 2]], prior[[0, 2]])
        np.testing.assert_array_equal(original[:, 1:], longer[:, 1:])
        self.assertNotAlmostEqual(original[1, 0], longer[1, 0])
        self.assertTrue(978 <= longer[1, 0] <= 1021)
        for value in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                offshore(*args, pressure_radius_km=value)


class MarineVerificationTests(unittest.TestCase):
    def test_prediction_ends_at_prior_hour(self) -> None:
        coords = np.array([[46, -131], [42, -130], [51, -135]])
        net = marine.MarineForecaster(coords).eval()
        for parameter in net.parameters():
            parameter.detach().zero_()
        history = np.zeros((1, marine.HISTORY, len(coords), 4), dtype="f")
        history[..., 0] = 1000
        history[:, -4, :, 0] = 1003
        history[:, -1, 2, 0] = np.nan
        fixed, trend, forecast = verify_marine._predict(history, np.array([900]), [net])
        np.testing.assert_array_equal(fixed, forecast)
        self.assertTrue(np.isnan(trend[0, :, 2, 0]).all())
        for h in (0, 1, 12, 18):
            self.assertAlmostEqual(
                float(trend[0, h, 0, 0]), 1000 - 3 * (1 - np.exp(-(h + 1) / 3)), places=4
            )

    def test_common_pressure_and_wind_masks_are_separate(self) -> None:
        truth = np.zeros((1, 1, 3, 3))
        first, second, third = (np.ones_like(truth) for _ in range(3))
        first[0, 0, 1, 1] = np.nan
        second[0, 0, 0, 2] = np.nan
        third[0, 0, 2, 0] = np.nan
        third[0, 0, 2, 1:] = [3, 4]
        n, sums = verify_marine._errors(truth, (first, second, third))
        np.testing.assert_array_equal(n[0, 0], [2, 1])
        np.testing.assert_allclose(sums[0, 0, 0], [2, 2, 2])
        np.testing.assert_allclose(sums[0, 0, 1], [np.sqrt(2), np.sqrt(2), 5])
        with self.assertRaises(ValueError):
            verify_marine._errors(truth, (first, second, third[:, :, :1]))

    def test_valid_week_grouping_weights_common_pairs(self) -> None:
        hours = np.array([[166, 167, 168], [167, 168, 169]])
        count = np.array([[1, 2, 1], [1, 0, 1]])
        sums = np.zeros((2, 3, 3))
        sums[..., 0] = count * 2
        sums[..., 1] = count * 3
        sums[..., 2] = np.where(hours < 168, count, count * 4)
        out = verify_marine._summarize(hours, count, sums)
        self.assertEqual(out["count"], 6)
        self.assertEqual(out["mae"]["marine"], 2)
        self.assertEqual(out["weeks_with_data"], 2)
        self.assertEqual(out["weeks_beating_both"], 1)
        self.assertEqual(verify_marine._summarize(hours, count * 0, sums * 0), {"count": 0})

    def test_real_fart_marine_v1_zero_conus_land_change(self) -> None:
        from pathlib import Path
        from pipeline.plains import buoys, companions, conditions
        from pipeline.plains.domain import mask

        rel = Path("data/plains/conus/releases")
        base = rel / "fart-conus-v2a"
        pkg = rel / "fart-marine-v1"
        if not pkg.is_dir():
            self.skipTest("fart-marine-v1 not packaged")
        pin = companions.digest(pkg / "manifest.json")
        info, rep = companions.check(pkg, "marine_v1", base, pin, 500000)
        idx = np.where(mask())
        comp = conditions.MarineV1Companion(pkg, info, rep, idx)
        self.assertGreater(len(comp.off_idx), 100000)

        # Build synthetic 27h raw buoy window with a deep offshore low (982 hPa)
        raw = np.full((27, buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)
        raw[..., 0] = 982.0
        raw[..., 1] = 10.0
        raw[..., 3] = 12.0
        raw[..., 4] = -6.0
        n_pac = comp.prepare(raw, 500000)
        self.assertGreaterEqual(n_pac, 10)
        fields = np.zeros((len(idx[0]), 18), dtype=np.float32)
        fields[:, 6] = 13.25  # exact 1013.25 hPa baseline (channel 6 = hPa - 1000)
        orig = fields.copy()
        out = comp.apply(fields.copy(), 6)
        self.assertTrue(np.isfinite(out).all())
        # Verify offshore Pacific cells changed while EVERY non-offshore cell is bit-for-bit 0.0 diff!
        off_mask = np.zeros(len(idx[0]), dtype=bool)
        off_mask[comp.off_idx] = True
        np.testing.assert_array_equal(out[~off_mask], orig[~off_mask])
        self.assertLess(float(np.min(out[off_mask, 6])), 0.0)  # deep 982 hPa low pulls below 1000 hPa!
