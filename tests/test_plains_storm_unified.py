"""Unit and cross-component checks for FART's private, unified storm study."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains.observations import hour
from scripts.fart_analysis.calendar import digest
from scripts.fart_unified import (
    arrays,
    blend,
    budget,
    calendar,
    compare,
    draft,
    forecast,
    local,
    network,
    quality,
    satellite,
    stations,
    sweeps,
    tendency,
    train,
    verification,
)

ISSUE = hour(datetime(2024, 6, 20, 0, tzinfo=UTC))


def launch_stamps() -> np.ndarray:
    now = 3600 * ISSUE
    return np.array([[v, v - 300, v - 120] for v in (now - 1200, now)])


class TimeTest(unittest.TestCase):
    def test_year_split(self) -> None:
        t = hour(datetime(2024, 12, 31, 21, tzinfo=UTC))
        h = np.array([1, 2, 3, 5])
        np.testing.assert_array_equal(
            arrays.same_year(t, h), [True, True, False, False]
        )
        self.assertEqual(arrays.training_split(t, h[:2]), 2024)
        for bad in (h, np.array([]), np.array([0]), np.array([61])):
            with self.assertRaises(ValueError):
                arrays.training_split(t, bad)
        t = hour(datetime(2026, 2, 2, 2, tzinfo=UTC))
        with self.assertRaises(ValueError):
            calendar.launch_path(Path("."), t, next(iter(sweeps.ANTENNAS)))
        with self.assertRaises(ValueError):
            arrays.training_split(t, np.array([1]))

    def test_development_comparison_cannot_open_reserve(self) -> None:
        for group in ("reserve", "audit", "train", "development", "../private"):
            with self.assertRaises(ValueError):
                compare.Reference(Path("."), group)
            with self.assertRaises(ValueError):
                blend.directory(Path("."), "abc", group, "observed-3", "wide")
            with self.assertRaises(ValueError):
                verification.verify(Path("."), group, {"key": None}, 1)
        with self.assertRaises(ValueError):
            train.folder(Path("."), "../prod")

    def test_mandatory_launch_history_and_extension(self) -> None:
        with patch.object(stations, "bounds", return_value=(43, 60)):
            np.testing.assert_array_equal(
                stations.hours(ISSUE, [1, 60, 23]),
                [0, 1, 20, 21, 22, 23, 43, 57, 58, 59, 60],
            )
        for h in ([], [0], [61]):
            with self.assertRaises(ValueError):
                stations.hours(ISSUE, h)

    def test_preissue_radar_rejects_stale_or_late(self) -> None:
        site = next(iter(sweeps.ANTENNAS))
        d = {
            "site": site,
            "coords": np.array(sweeps.ANTENNAS[site]),
            "keys": np.array([site + "_N0Q_x", site + "_N0B_y", site + "_N0B_later"]),
            "times": np.vstack((launch_stamps(), np.full((1, 3), ISSUE * 3600 + 200))),
            "dbz": np.zeros((3, 144, 144), dtype=np.int8),
        }
        d["dbz"][2] = 60
        z, _, s = sweeps.check(d, ISSUE, site)
        self.assertFalse(z.any())
        np.testing.assert_array_equal(s, launch_stamps())
        for row, col, delta in [(0, 2, 121), (1, 2, 121), (1, 1, -601), (1, 0, 1)]:
            wrong = d["times"].copy()
            wrong[row, col] += delta
            with self.assertRaises(ValueError):
                sweeps.check({**d, "times": wrong}, ISSUE, site)
        with self.assertRaises(ValueError):
            sweeps.check({**d, "keys": np.array(["x", "y", "z"])}, ISSUE, site)

    def test_goes_channel_time_and_creation(self) -> None:
        def stamp(t: int) -> str:
            return datetime.fromtimestamp(t, UTC).strftime("%Y%j%H%M%S")

        times = np.array([ISSUE * 3600 - i for i in [300, 300, 1500, 1500]])
        keys = [
            f"ABI-M6C{b}_G16_s123_e{stamp(v)}0_c{stamp(v + 60)}0.nc"
            for v, b in zip(times, ("13", "09", "13", "09"), strict=True)
        ]
        sample = {
            "issue": ISSUE,
            "keys": np.array(keys),
            "stamps": times,
            "data": np.broadcast_to(np.int8(1), (4, 1269, 1997)),
        }
        self.assertEqual(satellite.check(sample, ISSUE).shape[0], 4)
        with self.assertRaises(ValueError):
            satellite.check({**sample, "keys": sample["keys"][::-1]}, ISSUE)
        keys[0] = keys[0].split("_c")[0] + "_c" + stamp(ISSUE * 3600) + "1.nc"
        with self.assertRaises(ValueError):
            satellite.check({**sample, "keys": np.array(keys)}, ISSUE)

    def test_radar_current_distinct_from_advected_signal(self) -> None:
        tiles = np.zeros((2, 128, 128), "f")
        tiles[:, 32:96, 32:96] = 25
        tiles[:, 12:20, 12:20] = np.nan
        now = local.evidence(tiles, launch_stamps(), 1)
        later = local.evidence(tiles, launch_stamps(), 13)
        self.assertTrue(np.isfinite(now).all())
        self.assertGreater(now[..., local.CHANNELS.index("transport_20")].sum(), 0)
        self.assertEqual(later[..., local.CHANNELS.index("transport_20")].sum(), 0)
        self.assertTrue((now[..., 0] == 0).any())
        self.assertTrue((now[..., 0] == 1).any())
        np.testing.assert_array_equal(later[..., 0:5], now[..., 0:5])
        for t in (0, 61):
            with self.assertRaises(ValueError):
                local.evidence(tiles, launch_stamps(), t)

    def test_digests_and_site_order(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            p = folder / "4.npz"
            key = (np.array(["A", "B"]), np.array([24, 24]))
            np.savez_compressed(
                p, issue=4, method="m", site=key[0], lead=key[1], y=np.zeros(2)
            )
            ref = {"method": "m", "files": {"4": digest(p)}}
            arrays.read_file(folder, ref, 4, "y", key)
            with self.assertRaises(ValueError):
                arrays.read_file(folder, ref, 4, "y", (key[0][::-1], key[1]))
            p.write_bytes(p.read_bytes() + b".")
            with self.assertRaises(ValueError):
                arrays.read_file(folder, ref, 4, "y", key)


class LearningTest(unittest.TestCase):
    def test_routing_is_smooth_and_normalized(self) -> None:
        h = torch.arange(1.0, 61.0, requires_grad=True)
        a = network.routing(h)
        self.assertTrue((a >= 0).all())
        torch.testing.assert_close(a.sum(1), torch.ones_like(h))
        torch.testing.assert_close(
            a[torch.tensor([0, 3, 5, 7, 14, 17, 20, 59])],
            torch.tensor(
                [
                    [1.0, 0, 0],
                    [1.0, 0, 0],
                    [0.5, 0.5, 0],
                    [0, 1.0, 0],
                    [0, 1.0, 0],
                    [0, 0.5, 0.5],
                    [0.0, 0, 1],
                    [0.0, 0, 1],
                ]
            ),
        )
        (a[:, 0] + 2 * a[:, 1]).sum().backward()
        for j in [4, 8, 15, 21]:
            self.assertAlmostEqual(float(h.grad[j - 1]), 0)
        self.assertTrue((a[1:, 0] <= a[:-1, 0]).all())
        self.assertTrue((a[1:, 2] >= a[:-1, 2]).all())

    def test_parameters_and_matching_inputs(self) -> None:
        variants = [network.Storm(i) for i in (1, 3)]
        counts = [sum(p.numel() for p in m.parameters()) for m in variants]
        self.assertEqual(counts, [101655, 101669])
        self.assertEqual(network.TOTAL, len(arrays.CHANNELS))
        self.assertEqual(network.TOTAL, 115)
        mask = network.sensor_mask
        self.assertTrue(mask("observed").all())
        self.assertTrue(np.all(mask("weather")[network.WX :] == 0))
        np.testing.assert_array_equal(
            mask("sky"), np.maximum(mask("surface"), mask("satellite"))
        )
        np.testing.assert_array_equal(
            mask("observed"), np.maximum(mask("sky"), mask("radar"))
        )
        with self.assertRaises(ValueError):
            network.Storm(2)
        with self.assertRaises(ValueError):
            mask("later")

    def test_hidden_sensor_has_no_effect(self) -> None:
        x = torch.randn(3, network.TOTAL, 8, 8)
        h = torch.tensor([4.0, 12.0, 55.0])
        for source in ("weather", "surface", "satellite", "radar", "sky"):
            model = network.Storm(3, source, 8).eval()
            with torch.no_grad():
                p, _ = model(x, h)
                r, _ = model(x + 100 * (1 - model.mask), h)
                torch.testing.assert_close(p, r, atol=0, rtol=0)

    def test_output_and_gradients(self) -> None:
        x = torch.randn(5, network.TOTAL, 8, 8)
        h = torch.tensor([1, 6, 12, 18, 60])
        y = torch.zeros(5, 4, 8, 8)
        y[:, 0] = 12
        y[:, 2] = 4
        x[:, network.SKY] = 1
        x[:, network.SKY + local.CHANNELS.index("echo20")] = 0
        for n in (1, 3):
            m = network.Storm(n, width=8)
            p, parts = m(x, h)
            torch.testing.assert_close(p[:, :4].sum(1), torch.ones(5, 8, 8))
            self.assertEqual(parts.shape, (5, n, 7, 8, 8))
            loss = network.objective(p, parts, x, h, y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(
                all(
                    z.grad is not None and torch.isfinite(z.grad).all()
                    for z in m.parameters()
                )
            )
            self.assertTrue(
                (m.output.weight.grad.abs().reshape(n, -1).sum(1) > 0).all()
            )
            values, switch = forecast.predict(x, h, [m.eval()])
            forecast.check(values.numpy())
            self.assertTrue((switch[[0, 2, 4]] == 0).all())
            if n == 1:
                self.assertFalse(switch.any())

    def test_partial_observations_and_missing_cells(self) -> None:
        y = np.full((1, 128, 128), np.nan, dtype="f")
        y[0, :2, :4] = [4.99, 5, 20, 35]
        n = arrays.fractions(y)
        self.assertEqual(n.sum(), 8)
        np.testing.assert_array_equal(n[0, 0, 0], [2] * 4)
        counts = torch.from_numpy(n).permute(0, 3, 1, 2)
        p = torch.zeros(1, 7, 32, 32)
        p[:, :4] = 0.25
        score = network.stats(p, counts)[0].numpy()
        np.testing.assert_allclose(score[:4] / score[0], [1, 0.1875, 0.25, 0.1875])
        p[:, :, 1:, 1:] = 0.9
        np.testing.assert_array_equal(network.stats(p, counts)[0].numpy(), score)
        y[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            arrays.fractions(y)

    def test_auxiliary_targets_and_verification_agree(self) -> None:
        y = np.zeros((4, 128, 128), "f")
        y[:, 36:60, 36:60] = 24
        y[3] = np.nan
        obs = np.zeros((4, 32, 32, len(local.CHANNELS)), "f")
        obs[:2, ..., 0] = 1
        obs[1, ..., local.CHANNELS.index("echo20")] = 0.4
        x = torch.zeros(4, network.TOTAL, 32, 32)
        x[:, network.SKY :] = torch.from_numpy(obs).permute(0, 3, 1, 2)
        b = torch.from_numpy(arrays.fractions(y)).permute(0, 3, 1, 2)
        _, mass, now, ok = network.labels(b, x)
        weights, counts = quality.events(y, obs)
        np.testing.assert_allclose(mass[:, 0].numpy() * 16, weights[..., 0])
        np.testing.assert_array_equal(ok.permute(0, 2, 3, 1).numpy(), weights[..., 3:])
        np.testing.assert_array_equal(
            (now * ok).permute(0, 2, 3, 1).numpy(), counts[..., 3:]
        )
        np.testing.assert_array_equal(
            counts[:, 12, 12, 3:], [[1, 1, 0], [1, 0, 1], [1, 0, 0], [0, 0, 0]]
        )

    def test_proper_score_and_area_decomposition(self) -> None:
        y = np.zeros((2, 128, 128), "f")
        y[0, :64] = 30
        a = np.zeros((2, 1, 32, 32, 6), "f")
        a[0, 0, :16, :, 1] = 1
        r = np.zeros((2, 32, 32, len(local.CHANNELS)), "f")
        n, k, _, err, area, var, gain = quality.scores(a, y, r)
        self.assertEqual(n[0, 1], 2 * k[0, 1])
        self.assertEqual(err[0, 1, 0], 0)
        self.assertEqual(area[0, 1, 0], 0)
        self.assertEqual(gain[0, 1, 0], var[0, 1, 0])
        a[0, 0, :, :, 1] = 0.5
        *_, gain = quality.scores(a, y, r)
        self.assertAlmostEqual(float(gain[0, 1, 0]), 0)

    def test_development_bands_and_weighting(self) -> None:
        rows = np.ones((4, 5))
        rows[:, 2] = np.arange(4)
        v = train.performance(rows, np.array([1, 18, 30, 60]))
        self.assertAlmostEqual(v["loss"], 0.15 + 0.4 + 1.5)
        with self.assertRaises(ValueError):
            train.performance(rows, np.array([1, 18, 30, 32]))


class NativeTest(unittest.TestCase):
    def test_independent_rosters_may_over_lap_in_hour_only(self) -> None:
        from scripts.fart_unified import ranking

        info = {
            "cases": [
                {"issue": 100, "lead": 22, "sites": ["B", "A"]},
                {"issue": 100, "lead": 24, "sites": ["C", "D"]},
            ]
        }
        sites = np.repeat(list("ABCD"), 3)
        leads = np.array([22, 23, 24] * 2 + [24, 25, 26] * 2)
        by = dict(ranking.groups(info, 100, sites, leads))
        self.assertEqual(len(by[24]), 4)
        self.assertEqual(sum(len(ix) for ix in by.values()), len(sites))
        with self.assertRaises(ValueError):
            ranking.groups(info, 100, sites[:-1], leads[:-1])
        info["cases"][1]["sites"][0] = "A"
        sites[6:9] = "A"
        with self.assertRaises(ValueError):
            ranking.groups(info, 100, sites, leads)

    def test_equal_area_accounts_for_misses_and_excludes_missing(self) -> None:
        y = np.full((2, 128, 128), 0.0, "f")
        y[:, 8:20, 8:20] = 25
        y[:, :, 80:] = np.nan
        b = np.zeros_like(y)
        b[:, 50:62, 10:22] = 21
        b[:, :, 80:] = 35
        q = np.nan_to_num(y, nan=80.0)
        stats = compare.ranks(y, b, q[None], 7)
        self.assertTrue(np.all(stats[..., 2] == 2 * 144))
        self.assertTrue(np.all(stats[:, 0, 3] == 0))
        self.assertTrue(np.all(stats[:, 1, 3] == 2 * 144))
        self.assertTrue(np.all(stats[:, :, 0] == 2 * 80 * 128))

    def test_hold_areas_and_cores(self) -> None:
        rng = np.random.default_rng(22)
        x = rng.uniform(-5, 65, (70, 20, 20)).astype("f")
        other = rng.uniform(-5, 70, x.shape).astype("f")
        q = rng.uniform(0, 0.5, x.shape).astype("f")
        ok = rng.uniform(size=x.shape) > 0.05
        h = np.arange(1, 71)
        for key in blend.RECIPES:
            m = blend.interpolate(x, other, q, ok, h, key)
            fixed = (x >= 35) | ~ok | ((h <= 15) | (h >= 61))[:, None, None]
            np.testing.assert_array_equal(m[fixed], x[fixed])
            np.testing.assert_array_equal(x >= 35, m >= 35)
            self.assertTrue(np.all(m[x >= 5] >= 5))
            self.assertTrue(np.isfinite(m).all())
            self.assertTrue((x != m).any())
        with self.assertRaises(ValueError):
            blend.interpolate(x, other, q * np.nan, ok, h, "tight")
        f = blend.ramp(h)
        np.testing.assert_array_equal(f[20:56], np.ones(36))
        self.assertLess(f[15], 0.1)
        self.assertLess(f[59], 0.11)
        self.assertTrue(np.all(np.diff(f[:21]) >= 0))
        self.assertTrue(np.all(np.diff(f[55:]) <= 0))

    def test_draft_respects_invalid_cells(self) -> None:
        p = np.broadcast_to(np.array([0.8, 0.2, 0.1, 0.35, 0.4, 0.3], "f"), (32, 32, 6))
        mask = np.ones((128, 128), bool)
        mask[:, 64:] = False
        expanded = draft.expand(p, mask)
        np.testing.assert_allclose(expanded[:, :64, 1], 0.2, rtol=1.0e-6)
        self.assertFalse(expanded[:, 64:].any())
        q, guide = draft.guidance(expanded)
        self.assertFalse(q[:, 64:].any())
        self.assertTrue(np.isfinite(guide[3]).all())
        self.assertFalse(guide[0][:, 64:].any())

    def test_density_independent_of_tile_padding(self) -> None:
        b = np.full((2, 128, 128), 28.0, "f")
        b[1] = 0
        m = np.ones_like(b, dtype=bool)
        m[:, :, 45:] = False
        d = budget.coverage(b, m, 5)
        np.testing.assert_allclose(d[0][m[0]], 1, atol=1.0e-5)
        self.assertFalse(d[~m].any())
        self.assertFalse(d[1].any())
        p = np.full_like(d, 0.25)
        q = budget.effective(p, d, 0.5)
        self.assertAlmostEqual(q[0, 15, 15], 0.13)
        self.assertAlmostEqual(q[1, 15, 15], 0.25)
        low = np.full_like(p, 0.05)
        np.testing.assert_array_equal(budget.effective(low, d, 0.5), low)
        with self.assertRaises(ValueError):
            budget.effective(p, d * 2, 0.5)

    def test_weather_tendency_direction_and_unchanged_cores(self) -> None:
        x = np.zeros((2, 32, 32, network.TOTAL), "f")
        x[0, ..., tendency.COLUMNS] = -0.2
        x[1, ..., tendency.COLUMNS] = 0.2
        c = tendency.support(x)
        h = np.full(2, 45)
        mask = np.ones_like(c, bool)
        base = np.full_like(c, 23.0)
        base[:, :, :24] = 36.0
        alt = np.full_like(c, 29.0)
        p = np.full_like(c, 0.04)
        d = np.full_like(c, 0.15)
        m = tendency.render_field(base, alt, p, d, c, mask, h, "trend")
        np.testing.assert_array_equal(m[:, :, :24], base[:, :, :24])
        self.assertLess(m[0, 32, 32], 20)
        self.assertEqual(m[1, 32, 32], 23)
        q = tendency.moderate(p + 0.2, d, c, "trend")
        self.assertTrue(np.all(q[1] > q[0]))
        z = tendency.moderate(p + 0.2, d, c, "decay")
        np.testing.assert_array_equal(z[0], z[1])

    def test_empty_radar_decisions_and_threshold_consistency(self) -> None:
        forecast.check(np.array([0.8, 0.4, 0.1, 0.1, 0.3, 0.3]))
        for y in (
            [0.2, 0.4, 0.1, 0, 0, 0],
            [0.6, 0.2, 0.5, 0, 0, 0],
            [0.4, 0.4, 0.1, 0, 0, 1.1],
            [0.5, 0.2, np.nan, 0, 0, 0],
        ):
            with self.assertRaises(ValueError):
                forecast.check(np.array(y))


class TradeTest(unittest.TestCase):
    def test_curve_additions_are_nested_and_ties_kept_together(self) -> None:
        from scripts.fart_unified import trade

        counts = np.zeros(trade.BINS + 1, np.int64)
        counts[1000] = 2
        counts[9000] = 2
        cuts = trade.select(counts, 1, 1000)
        self.assertEqual((counts[cuts[0] :]).sum(), 0)
        self.assertEqual((counts[cuts[1] :]).sum(), 2)
        self.assertEqual((counts[cuts[2] :]).sum(), 2)
        self.assertEqual((counts[cuts[3] :]).sum(), 4)
        old = np.array([[24, 20, 15, 0, 0]])
        proposed = np.array([[24, 18, 23, 26, 0]])
        levels = np.array([[0, 0, 1000, 9000, 3000]])
        result = trade.masks(old, proposed, levels, cuts)
        np.testing.assert_array_equal(result[0], old >= 20)
        np.testing.assert_array_equal(result[-1], proposed >= 20)
        self.assertTrue(np.all(result[1:-1] <= result[2:]))
        self.assertTrue(result[:, 0, 0].all())
        self.assertFalse(result[1:, 0, 1].any())

    def test_curve_forbids_out_of_budget_counts(self) -> None:
        from scripts.fart_unified import trade

        scores = np.tile([1050, 50, 100, 5, 40, 120], (8, 1)).astype("d")
        thresholds = np.arange(6)[::-1]
        scores[4, 2] += 4
        with self.assertRaises(ValueError):
            trade.summarize(scores, thresholds)
        scores[4, 2] -= 1
        summary = trade.summarize(scores, thresholds)
        self.assertEqual(summary["3"]["added_false_per_1000"], 3.0)
        self.assertEqual(summary["3"]["false_delta"], 3)
        self.assertAlmostEqual(summary["3"]["fss33"], 1 / 3)
