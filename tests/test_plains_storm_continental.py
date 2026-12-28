"""Cross-check continuous-domain operators against the pinned patch experiment."""

import unittest
from unittest import mock

import numpy as np
import torch

from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_radar as radar
from scripts.fart_unified import continental_rank as cr
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import draft, overlap, revival, risk_maps, tendency


class Inputs(unittest.TestCase):
    def test_weather_and_projection_against_original(self) -> None:
        rng = np.random.default_rng(462)
        state = rng.normal(size=(2, 32, 32, len(ci.f.FIELDS))).astype("f2")
        state[0, 11, 5] = np.nan
        state[:, 17, :, 7] = np.nan
        state[1, :4, :4, 0] = np.nan
        loc = ci.coords((340, 60), (128, 128))
        with mock.patch.object(ci.f, "tile", return_value=loc):
            prior = ci.f.forecast(state, "case", 454530, 39)
        for a, b in zip(ci.weather(loc, state, 454530, 39), prior, strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            ci.weather(loc, state, 454530, 61)

    def test_stations_no_influence_outside_180km(self) -> None:
        loc = ci.coords((448, 412), (128, 128))
        xy = ci.grid.transform().transform(loc.lon[0, 0], loc.lat[0, 0])
        tree = ci.f.cKDTree(np.tile(np.array(xy), (12, 1)))
        values = np.ones((12, len(ci.f.SURF) - 2), "f")
        values[:, 6] = np.nan
        with (
            mock.patch.object(ci.f, "tree", return_value=tree),
            mock.patch.object(ci.f, "tile", return_value=loc),
            mock.patch.object(
                ci.f, "interpolation", wraps=ci.f.interpolation.__wrapped__
            ),
        ):
            result = ci.station_field(loc, values)
            np.testing.assert_array_equal(result, ci.f.surface(values, "case"))
            self.assertFalse(result[-1, -1].any())
            self.assertEqual(result[0, 0, -2], 1)
            self.assertEqual(result[0, 0, -1], 0)

    def test_cloud_averages_preserve_missingness(self) -> None:
        loc = ci.coords((180, 120), (128, 128))
        scene = ci.f.Satellite(None)
        rng = np.random.default_rng(21)
        scene.raw = rng.integers(-64, 45, size=(4, 444, 444), dtype=np.int8)
        scene.raw[0, loc.index[0], loc.index[1]][:8, :8] = ci.f.abi.MISSING
        scene.period = 1080
        with (
            mock.patch.object(ci.f, "tile", return_value=loc),
            mock.patch.object(
                scene, "upstream", return_value=np.zeros((32, 32, 6), "f")
            ),
        ):
            actual = ci.cloud_field(loc, scene)
            expected = scene.make("case", np.zeros((32, 32, 2), "f"), 25)
            np.testing.assert_array_equal(actual.clip(-6, 6), expected[..., :9])
            self.assertFalse(actual[:2, :2].any())

    def test_no_subsurface_inputs_or_winds(self) -> None:
        g = np.array(
            [[875, 0, 0, 0, 0, 1300], [799, 0, 0, 0, 0, 1800], [690, 0, 0, 0, 0, 2720]],
            "f",
        )
        u = np.zeros((3, 8, 5), "f")
        u[..., 4] = [600, 1450, 3150, 5450, 6800, 8000, 9700, 11200]
        u[..., 2:4] = 10
        x = np.zeros((3, 14), "f")
        a = ci.snapshot(g, u, x)
        self.assertTrue(np.isfinite(a[0, 7]))
        self.assertTrue(np.isnan(a[1:, 7]).all())
        self.assertTrue(np.isnan(a[1:, 9]).all())
        self.assertTrue(np.isnan(a[1:, 22:24]).all())
        self.assertTrue(np.isnan(a[2, [10, 11, 18, 19, 20]]).all())
        self.assertTrue(np.isfinite(a[:, 24:26]).all())
        run.exclude_underground(x, g, u)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(a[:, :14]))

    def test_rejects_wrong_issuance(self) -> None:
        self.assertEqual(ci.instant(ci.ISSUE).strftime("%Y%m%d%H"), ci.STAMP)
        with self.assertRaises(ValueError):
            run.Part({"pop_1h": np.ones(5)}, 24, np.arange(2))._row("pop_1h", 25)
        with self.assertRaises(ValueError):
            run.Part({"future": np.ones(5)}, 24, np.arange(2))._row("future", 24)


class RadarAssembly(unittest.TestCase):
    def test_blend_and_partial_sweep_at_edge(self) -> None:
        v = np.ones((32, 32, len(ci.local.CHANNELS)), "f")
        d = np.zeros((66, 70, v.shape[-1]), "f")
        w = np.zeros(d.shape[:2], "f")
        radar.add(v, d, w, (2, 3))
        v[..., 1] = 3
        radar.add(v, d, w, (2, 3))
        values = radar.finish(d, w)
        self.assertFalse(values[33:].any())
        np.testing.assert_allclose(values[12, 12, :3], [1, 2, 1])
        self.assertGreater((w > 1).sum(), 200)
        self.assertTrue(np.all(values[w == 0] == 0))
        v[..., 0] = 0
        old = w.copy()
        radar.add(v, d, w, (-18, -19))
        np.testing.assert_array_equal(w, old)
        v[..., 0] = 1
        radar.add(v, d, w, (-18, -19))
        self.assertFalse(w[-1].any())
        self.assertFalse(w[:, -1].any())

    def test_low_weight_tapers_without_false_support(self) -> None:
        d = np.zeros((4, 5, len(ci.local.CHANNELS)), "f")
        w = np.zeros(d.shape[:2], "f")
        d[2, 2] = 0.05
        w[2, 2] = 0.05
        result = radar.finish(d, w)
        self.assertAlmostEqual(result[2, 2, 0], 0.2, places=6)
        w[2, 2] = -1
        with self.assertRaises(ValueError):
            radar.finish(d, w)


class Coverage(unittest.TestCase):
    def setUp(self) -> None:
        r = np.random.default_rng(930)
        self.p = r.uniform(0.001, 0.7, size=(32, 32)).astype("f2")
        self.q = r.uniform(0.03, 0.42, size=(4, 4)).astype("f2")
        self.valid = r.random((128, 128)) > 0.05
        self.valid[:41, :43] = False
        self.b = np.where(self.valid, r.uniform(5, 40, size=(128, 128)), -32).astype(
            "f"
        )

    def test_grouped_logits_match_wet_amount_and_location(self) -> None:
        torch.manual_seed(813)
        model = cr.rank.Rank("scale").eval()
        torch.nn.init.normal_(model.out.weight)
        x = torch.rand(3, cr.rank.TOTAL, 32, 32)
        x[1, 6, :8, :8] = 0
        with torch.inference_mode():
            for old, new in zip(model(x), cr.scale(model, x), strict=True):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
        z = torch.ones(2, 16, 48)
        self.assertTrue(torch.equal(cr.grouped(z), torch.full((2, 2, 6), 64.0)))
        with self.assertRaises(ValueError):
            cr.grouped(z[:, :, :39])

    def test_probabilities_and_weather_change_on_128(self) -> None:
        old = risk_maps.enlarge(self.p[None], self.valid[None])[0]
        np.testing.assert_array_equal(cr.enlarge(self.p, self.valid), old)
        P = np.repeat(self.p[..., None], 6, axis=2)
        values, prob = draw.expanded(P, self.valid)
        np.testing.assert_array_equal(values, draft.expand(P, self.valid))
        self.assertFalse(prob[~self.valid].any())
        x = np.random.default_rng(6).normal(size=(32, 32, len(ci.f.WX))).astype("f2")
        np.testing.assert_array_equal(draw.support(x), tendency.support(x[None])[0])

    def test_frozen_area_and_rank_decisions(self) -> None:
        p = cr.enlarge(self.p, self.valid)
        for h in (13, 15, 16, 18, 27, 48, 60):
            for rule, z in zip(
                ("location", "light"),
                cr.decide(self.b, self.valid, h, p, self.q),
                strict=True,
            ):
                old = overlap.adjust(
                    self.b[None],
                    self.valid[None],
                    np.array([h]),
                    p[None],
                    self.q[None],
                    rule,
                )[0]
                np.testing.assert_array_equal(old, z)
        with self.assertRaises(ValueError):
            cr.decide(self.b, self.valid, 50, p, self.q * 100)

    def test_constant_fields_have_no_internal_tile_boundaries(self) -> None:
        b = np.full((384, 512), 19.3, "f")
        p = np.full((96, 128), 0.39, "f2")
        q = np.full((12, 16), 0.27, "f2")
        valid = np.ones_like(b, bool)
        for x in cr.refine(b, b, valid, 42, p, q):
            self.assertLess(np.ptp(x[154:-154, 154:-154]), 0.001)
        with self.assertRaises(ValueError):
            cr.pool(valid[:130])

    def test_receipt_and_intensity_precision(self) -> None:
        b = np.array([[18, 19, 20, 34, 35, 50, -32]], "f")
        x = np.array([[19.99999, 19.114, 20, 34.9999, 35, 50, -32]], "f")
        v = np.ones_like(x, bool)
        out = draw.serialized(x, b, v, 56)
        np.testing.assert_array_equal(out >= 20, x >= 20)
        np.testing.assert_array_equal(out >= 35, b >= 35)
        with self.assertRaises(ValueError):
            draw.serialized(x, b, v, 15)
        x[0, 4] += 1
        with self.assertRaises(ValueError):
            draw.serialized(x, b, v, 56)

    def test_lost_echo_matches_earlier_instrument(self) -> None:
        prior = np.where(self.valid, 21, -32).astype("f")
        gap = np.full_like(prior, -32)
        ids = np.stack([revival.lagged.encode(x, self.valid) for x in (prior, gap)])
        target = self.b.copy()
        target[(self.b < 20) & self.valid] = 21
        check = revival.eligible(ids, self.b, target, self.valid)
        old = target.copy()
        old[check] = revival.adjust(
            self.b[check], target[check], np.zeros(check.sum(), "f")
        )
        np.testing.assert_array_equal(
            draw.half((prior, gap), self.b, target, self.valid, 36), old
        )
        np.testing.assert_array_equal(
            draw.half((prior, gap), self.b, target, self.valid, 35), target
        )


class FixedNet(torch.nn.Module):
    def sample(
        self, x: torch.Tensor, s: torch.Tensor, z0: torch.Tensor, support: torch.Tensor
    ) -> torch.Tensor:
        return z0 * 0.02 + support * (0.28 + x[:, 0:1] * 0.2)


class Drawing(unittest.TestCase):
    def test_tile_blend_equals_original_with_identical_support(self) -> None:
        net = FixedNet().eval()
        rng = np.random.default_rng(8)
        z = rng.normal(size=(222, 323)).astype("f")
        x = np.zeros((14, *z.shape), "f")
        x[0, :120, 150:] = 0.16
        x[4, 70:150, 140:] = 0.25
        sc = np.ones(6, "f")
        conf = draw.gen.dry_envelope_mask(torch.from_numpy(x)[None])[0, 0].numpy()
        old, measures = draw.gen.run_conus_tiles(net, x, sc, z, batch_size=3)
        a, k, n = draw.sample(net, x, sc, z, conf, 96, 3)
        np.testing.assert_array_equal(old, a)
        self.assertEqual((k, n), (measures.active_tiles, measures.total_tiles))
        empty, k, n = draw.sample(net, x, sc, z, np.zeros_like(conf), 96, 3)
        self.assertFalse((empty >= 5).any())
        self.assertEqual(k, 0)
        self.assertGreater(n, 0)


class EngineeringReport(unittest.TestCase):
    def test_crossings_by_opportunity(self) -> None:
        from scripts.fart_unified import continental_report as report

        table = np.array([[[4, 20], [8, 40], [1, 5]], [[3, 15], [6, 30], [6, 30]]])
        result = report.boundary_ratio(table)
        self.assertEqual(result["both"]["relative"], 1)
        table[1, 1, 0] *= 2
        result = report.boundary_ratio(table)
        self.assertEqual(result["x"]["relative"], 1)
        self.assertEqual(result["y"]["relative"], 2)
        self.assertAlmostEqual(result["both"]["relative"], 20 / 14)
        self.assertIsNone(report.boundary_ratio(table * 0)["both"]["relative"])
        with self.assertRaises(ValueError):
            report.boundary_ratio(table[::-1, :, ::-1])

    def test_detect_changing_coverage_and_missing_controls(self) -> None:
        from scripts.fart_unified import continental_report as report

        x = np.zeros((16, 32), "f")
        x[:, :8] = 20
        base = run.metrics(x, x, x, np.ones_like(x, bool))
        row = {"maps": dict.fromkeys(run.FORECASTS, base), "details": {}}
        rows = {
            h: dict(row, details={"reconstruction20": 0} if h in run.CONTROL else {})
            for h in range(12, 61)
        }
        report.check_rows(rows)
        agg = report.totals(rows, report.WINDOWS["late"], "half")
        self.assertEqual(agg["frames"]["20"]["area"], 25 * 16 * 8)
        self.assertEqual(agg["frames"]["20"]["relative_area"], 1)
        self.assertIsNone(agg["frames"]["35"]["relative_area"])
        rows[36]["details"] = {}
        with self.assertRaises(ValueError):
            report.check_rows(rows)
        rows[36]["details"] = {"reconstruction20": 0}
        rows[49]["maps"] = dict(row["maps"], half=dict(base, up20=1))
        with self.assertRaises(ValueError):
            report.check_rows(rows)
        rows[49]["maps"] = dict(row["maps"])
        base["frames"]["5"]["gone"] = 7
        with self.assertRaises(ValueError):
            report.check_rows(rows)

    def test_reject_archive_changes_and_wrong_leads(self) -> None:
        import tempfile
        from pathlib import Path

        from scripts.fart_unified import continental_report as report

        valid = np.ones((4, 8), bool)
        x = np.full(valid.shape, draw.gen.CLEAR_DBZ, "f")
        x[0, 1:4] = [19.99, 20, 35.22]
        packed = run.grids.pack("reflectivity", x)
        test = {
            "details": {},
            "maps": {k: {"sha": run.fingerprint(x)} for k in run.FORECASTS},
        }
        with (
            tempfile.TemporaryDirectory() as home,
            mock.patch.object(ci, "SIZE", x.shape),
        ):
            folder = Path(home)
            f = folder / "36.npz"
            np.savez(f, method="a", lead=36, **dict.fromkeys(run.FORECASTS, packed))
            test["details"]["example"] = run.digest(f)
            out = report.example(folder, "a", 36, test, valid)
            np.testing.assert_array_equal(out["half"], x)
            with self.assertRaises(ValueError):
                report.example(folder, "b", 36, test, valid)
            test["maps"]["half"] = {"sha": "changed"}
            with self.assertRaises(ValueError):
                report.example(folder, "a", 36, test, valid)
            f.write_bytes(b"bad data")
            with self.assertRaises(ValueError):
                report.example(folder, "a", 36, test, valid)


class RegionalDisplays(unittest.TestCase):
    def test_change_display_pools_edges_and_counts_native_cells(self) -> None:
        from scripts.fart_unified import continental_plot as plot

        a = np.zeros((4, 7), "f")
        b = a.copy()
        a[1, 1] = 20
        a[3, 6] = 20
        b[1, 0] = 20
        b[3, 6] = 20
        b[0, 6] = 80
        valid = np.ones_like(a, bool)
        valid[0, 6] = False
        (x, y, delta), counts = plot.classify(a, b, valid)
        self.assertEqual(delta.shape, (2, 3))
        self.assertEqual(delta[0, 0], 5)
        self.assertEqual(delta[1, 2], 2)
        self.assertEqual(y[0, 2], 1)
        self.assertEqual(counts, (2, 2, 1, 1))
        np.testing.assert_array_equal(x, y)
        with self.assertRaises(ValueError):
            plot.classify(a, b[1:], valid)

    def test_geographic_partition_conserves_all_counts(self) -> None:
        from scripts.fart_unified import continental_regions as zones

        area = np.array([1, 1, 1, 1, 0], bool)
        land = np.array([1, 1, 0, 0, 0], bool)
        support = np.array([1, 0, 1, 0, 1], bool)
        regions = zones.groups(area, land, support)
        np.testing.assert_array_equal(regions, [1, 2, 3, 4, 0])
        old = np.array([8, 35, 20, 5, 0], "f")
        new = np.array([20, 35, 0, 10, 0], "f")
        a = zones.tally(old, new, regions)
        np.testing.assert_array_equal(a.sum(0), [4, 4, 3, 2, 2, 1, 1, 1, 1, 0, 1])
        self.assertEqual(a[0, 5], 1)
        self.assertEqual(a[2, 6], 1)
        new[1] = 36
        with self.assertRaises(ValueError):
            zones.tally(old, new, regions)
        with self.assertRaises(ValueError):
            zones.groups(area, support, land)


class Attribution(unittest.TestCase):
    def test_rounding_vs_class_conservation(self) -> None:
        from scripts.fart_unified import continental_attribution as alt

        a = np.array([19.997, 20.002, 34.998, 35.004, 5.001, 15.0], "f")
        valid = np.array([1, 1, 1, 1, 1, 0], bool)
        original = alt.round_public(a, valid)
        retained = draw.serialized(a, a, valid, None)
        np.testing.assert_array_equal(
            alt.changes(retained, original, valid), [1, 0, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            alt.changes(retained, original, valid, 35), [0, 0, 1, 0, 0, 0]
        )
        self.assertEqual(original[-1], draw.gen.CLEAR_DBZ)
        with self.assertRaises(ValueError):
            alt.changes(a, original[:-1], valid, 5)
        with self.assertRaises(ValueError):
            alt.round_public(a, valid.astype("i"))

    def test_three_class_transition_table(self) -> None:
        from scripts.fart_unified import continental_attribution as alt

        x = np.repeat(np.arange(-1, 2, dtype="i1"), 3)
        y = np.tile(np.arange(-1, 2, dtype="i1"), 3)
        stats = alt.compare(x, y)
        self.assertEqual(stats["same"], 2)
        self.assertEqual(stats["opposite"], 2)
        self.assertEqual(stats["audit_only"], 2)
        self.assertEqual(stats["paired_only"], 2)
        self.assertEqual(stats["paired_add"], 3)
        self.assertEqual(stats["audit_drop"], 3)
        with self.assertRaises(ValueError):
            alt.compare(x, y * 2)

    def test_retained_raw_and_reentry(self) -> None:
        from scripts.fart_unified import continental_stages as stages

        m = np.array([1, 1, 0, 1, 1], bool)
        raw = np.array([20, 21, 39, 0, 26], "f")
        gates = {"gate": np.array([1, 0, 1, 0, 1], bool)}
        fields = {
            "A": np.array([20, 19, 23, 20, 25], "f"),
            "B": np.array([19, 20, 23, 20, 25], "f"),
        }
        self.assertEqual(
            stages.trace(m, 20, raw, gates, fields),
            {
                "raw": 3,
                "gate": 2,
                "A": 2,
                "B": 2,
                "A_return": 0,
                "B_return": 1,
            },
        )
        with self.assertRaises(ValueError):
            stages.trace(m, 20, raw, {"bad": raw}, fields)
        with self.assertRaises(ValueError):
            stages.trace(m, 20, raw, gates, {"bad": raw[:-1]})
        with self.assertRaises(ValueError):
            stages.trace(m, 20, raw[:-1], gates, fields)
        self.assertEqual(stages.trace(m, 35, raw, gates, fields)["B"], 0)

    def test_quantile_scope(self) -> None:
        from scripts.fart_unified import continental_stages as stages

        self.assertEqual(stages.describe(np.array([])), [])
        self.assertEqual(stages.describe(np.arange(21)), [0, 5, 10, 15, 19, 20])
        with self.assertRaises(ValueError):
            stages.describe(np.array([0.5, np.nan]))
