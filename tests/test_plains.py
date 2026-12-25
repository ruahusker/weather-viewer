"""Offline contracts for observation-only forecasts and the numerical viewer."""

from __future__ import annotations

import io
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import shapely

from pipeline.plains import aviation, domain, grids, live, observations, products
from pipeline.plains.archive import catalog
from pipeline.plains.columns import PRESSURES
from pipeline.plains.records import LAGS, History, Window
from pipeline.plains.service import slot
from pipeline.plains.thermo import apparent, condensation, diagnostics, wet_bulb

STAMP = "2025123118"
HOUR = observations.hour(datetime(2025, 12, 31, 18, tzinfo=UTC))
SITES = [
    {"id": "OMA", "country": "US", "lat": 41.30, "lon": -95.89, "asos": True, "gauge": True},
    {"id": "ABC", "country": "US", "lat": 41.0, "lon": -95.0, "asos": False, "gauge": False},
]
HAS_TORCH = find_spec("torch") is not None
HAS_CV2 = find_spec("cv2") is not None


class ReportTests(unittest.TestCase):
    def test_falling_precipitation_excludes_blowing_vicinity_and_unknown(self) -> None:
        from pipeline.plains.phase_data import phase

        for code, label in {
            "": 0,
            "VCSH BLSN BR": 0,
            "FZFG DRRA": 0,
            "UP": -1,
            "+TSGR": -1,
            "-DZ": 1,
            "+TSRAGR": 1,
            "RA BLSN": 1,
            "-SHSN": 2,
            "SG BR": 2,
            "PL": 3,
            "FZRA": 3,
            "-FZDZ BR": 3,
            "-SNRA": 3,
            "+SN RA": 3,
            "SN PL": 3,
        }.items():
            with self.subTest(code=code):
                self.assertEqual(phase(code), label)

    def test_asos_mirror_uses_right_closed_utc_windows_and_missing_minutes(self) -> None:
        from pipeline.plains.gust_archive import minute_labels

        start = observations.hour(datetime(2025, 7, 1, tzinfo=UTC))
        text = ["station,station_name,valid(UTC),sknt,gust_sknt"]
        text.extend(f'OMA,"Omaha, NE",2025-06-30 23:{m:02},4,12' for m in range(1, 60))
        text += ["OMA,Test,2025-07-01 00:00,4,31", "OMA,Test,2025-07-01 00:01,4,47"]

        def parse(rows: list[str]) -> tuple[np.ndarray, np.ndarray]:
            return minute_labels("\n".join(rows).encode(), "OMA", start, start + 1)

        times, peaks = parse(text + [text[1]])
        self.assertEqual(times.tolist(), [start])
        self.assertEqual(peaks.tolist(), [31])
        self.assertFalse(parse([text[0], *text[2:]])[0].size)
        self.assertFalse(parse(text + ["OMA,Test,2025-07-01 00:00,4,51"])[0].size)
        self.assertFalse(parse([*text[:-2], "OMA,Test,2025-07-01 00:00,4,M"])[0].size)
        with self.assertRaises(ValueError):
            parse(text + ["DSM,Test,2025-07-01 00:00,4,31"])

    def test_hourly_peak_needs_all_minutes_and_agreeing_duplicates(self) -> None:
        from pipeline.plains.gust_archive import decode

        def line(i: int, gust: int = 14, offset: int = 6) -> bytes:
            h, m = divmod(17 * 60 + i, 60)
            clock = f"20250503{h:02d}{m:02d}{(h + offset) % 24:02d}{m:02d}"
            stamp = ("14942KOMA OMA" + clock).ljust(69)
            return f"{stamp}{90:5d}{10:5d}{100:5d}{gust:5d}".encode()

        # An hour ending exactly at midnight UTC has no minute from the following hour.
        rows = [line(i, 46 if i == 60 else 14) for i in range(1, 61)]
        query = ("KOMA", 2025, 5)
        t, gust = decode(b"\n".join(rows + [rows[0], line(0, 66), line(61, 70)]), *query)
        self.assertEqual([observations.instant(i) for i in t], [datetime(2025, 5, 4, tzinfo=UTC)])
        self.assertEqual(gust.tolist(), [46])
        for invalid in (
            rows[:-1] + [rows[0]],
            rows + [line(59, 56)],
            rows[:-1] + [line(60, 999)],
            rows[:-1] + [line(60, offset=4)],
            rows[:-1] + [rows[-1].replace(b"KOMA", b"KLNK")],
        ):
            self.assertEqual(decode(b"\n".join(invalid), *query)[0].size, 0)
        mountain = [line(i, offset=7) for i in range(1, 61)]
        self.assertEqual(decode(b"\n".join(mountain), *query)[0].tolist(), (t + 1).tolist())
        # An over-width sensor field shifts the wind columns to the right.
        # A fixed slice here would mistake a direction of 165 for a 65 kt gust.
        wide = (rows[7][:29] + b"  [95069.00][ ]").ljust(71) + b"  167   15  165   22"
        other = rows.copy()
        other[7] = wide
        np.testing.assert_array_equal(decode(b"\n".join(other), *query)[1], gust)

    def test_latest_in_preceding_hour_and_trusted_gauges(self) -> None:
        text = """station,valid,tmpf,dwpf,drct,sknt,gust,mslp,alti,skyc1,skyl1,skyc2,skyl2,skyc3,skyl3,vsby,p01i,wxcodes
OMA,2025-12-31 18:01,89,50,180,5,M,1013,29.8,CLR,M,M,M,M,M,10,0.9,RA
OMA,2025-12-31 17:10,20,18,0,0,M,1010,29.8,CLR,M,M,M,M,M,10,0,M
ABC,2025-12-31 17:59,33,42,M,0,M,1010,29.8,CLR,M,M,M,M,M,10,0.5,M
OMA,2025-12-31 18:00,35,31,270,10,15,1014,29.8,BKN,700,OVC,3000,M,M,2,T,-SN
"""
        hours, ids, reports = observations.surface_rows(io.BytesIO(text.encode()), SITES)
        self.assertEqual(len(ids), 3)
        current = reports[(ids == 0) & (hours == HOUR)][0]
        self.assertAlmostEqual(current[0], 35)
        self.assertAlmostEqual(current[2], 10 * observations.KT_MPH, places=4)
        self.assertAlmostEqual(current[5], 15 * observations.KT_MPH, places=4)
        np.testing.assert_allclose(current[[6, 8, 9, 10, 11, 12, 13]], [14, 0, 100, 2, 0.7, 1, 1])
        nearby = reports[ids == 1][0]
        self.assertTrue(np.isnan(nearby[1]) and np.isnan(nearby[8]))
        self.assertEqual(nearby[2], 0)
        self.assertEqual(reports[hours == HOUR + 1, 0].item(), 89)

    def test_aviation_only_routine_reports_and_eligible_times(self) -> None:
        ob = {
            "icaoId": "KOMA",
            "metarType": "METAR",
            "obsTime": HOUR * 3600 - 360,
            "lat": 41.30,
            "lon": -95.89,
            "rawOb": "KOMA 311754Z 00000KT 10SM CLR M02/M03",
            "temp": -2,
            "dewp": -3,
            "visib": "10+",
            "cover": "CLR",
            "wspd": 0,
        }
        for extra in (
            {"rawOb": "TAF KOMA"},
            {"metarType": "TAF"},
            {"obsTime": HOUR * 3600 + 60},
            {"obsTime": (HOUR - 1) * 3600},
            {"lon": -120},
            {"icaoId": "KZZZ"},
        ):
            self.assertTrue(np.isnan(aviation.decode([dict(ob, **extra)], SITES, HOUR)).all())
        value = aviation.decode([ob], SITES, HOUR)
        self.assertAlmostEqual(value[0, 0], 28.4, places=4)
        self.assertTrue(np.isnan(value[0, 8]))
        self.assertEqual(value[0, 10], 10)
        self.assertTrue(np.isnan(value[1]).all())

    def test_balloon_launch_and_measurement_filter(self) -> None:
        def flight(t: int, temp: float) -> dict:
            return {
                "station": "KOAX",
                "valid": observations.instant(t).isoformat(),
                "profile": [
                    {"pres": 500, "tmpc": temp, "dwpc": -28, "drct": 180, "sknt": 41, "hght": 5500},
                    {"pres": 525, "tmpc": 14},
                ],
            }

        data = observations.balloon_json(
            {"profiles": [flight(HOUR - 6, -22), flight(HOUR + 6, -10)]}, [{"id": "KOAX"}], HOUR - 6
        )
        self.assertEqual(np.isfinite(data).sum(), 5)
        np.testing.assert_allclose(data[0, 3, [0, 1, 3, 4]], [-22, -28, 41, 5500])

    def test_input_window_never_sees_later_reports(self) -> None:
        samples = np.broadcast_to(np.arange(200)[:, None, None], (200, 2, 16)).copy()
        air = np.broadcast_to(np.arange(17)[:, None, None, None] * 12, (17, 2, 8, 5)).copy()
        series = History(0, samples, air)
        win = series.inputs(np.array([60, 61, 62, 71]))
        np.testing.assert_array_equal(win.surface[..., 0, 0], win.hours[:, None] - LAGS)
        np.testing.assert_array_equal(win.upper[:, 0, 0, 0, 0], [48, 48, 60, 60])
        np.testing.assert_array_equal(win.age, [12, 13, 2, 11])
        with self.assertRaises(ValueError):
            series.inputs(np.array([24]))
        with self.assertRaises(ValueError):
            series.labels(np.array([165]), np.array([48]), np.array([0]))

    def test_missing_state_or_sounding_fails_closed(self) -> None:
        sites = catalog()["surface"]
        base = np.ones((1, len(LAGS), len(sites), 16), np.float32)
        upper = np.ones((1, 3, 49, 8, 5), np.float32)
        win = Window(np.array([HOUR]), base, upper)
        self.assertEqual(live.check_coverage(win, sites)["surface"], len(sites))
        base[0, 0, [j for j, s in enumerate(sites) if s["state"] == "IA"]] = np.nan
        with self.assertRaises(ValueError):
            live.check_coverage(win, sites)
        base[:] = 1
        upper[:] = np.nan
        with self.assertRaises(ValueError):
            live.check_coverage(win, sites)
        with self.assertRaisesRegex(ValueError, "Future"):
            live.collect(HOUR + 24 * 365 * 150, refresh=False)

    def test_corrupt_report_is_a_gap_then_repairable(self) -> None:
        with tempfile.TemporaryDirectory() as location, patch.object(live, "LIVE", Path(location)):
            path = live.obs_path("surface", HOUR)
            path.parent.mkdir()
            path.write_bytes(b"broken")
            with self.assertLogs(live.LOG, "WARNING"):
                self.assertTrue(np.isnan(live.cached("surface", HOUR, (2, 2))).all())
                live.merge("surface", HOUR, np.array([[1.0, 2.0], [3.0, 4.0]]))
            live.merge("surface", HOUR, np.array([[np.nan, 3.0], [7.0, np.nan]]))
            np.testing.assert_array_equal(live.cached("surface", HOUR, (2, 2)), [[1.0, 3.0], [7.0, 4.0]])

    def test_retry_slots(self) -> None:
        start = observations.instant(HOUR)
        for minute, expected in ((15, None), (16, 16), (27, 16), (29, 29), (51, 43), (52, None)):
            self.assertEqual(
                slot(start.replace(minute=minute)), None if expected is None else (STAMP, expected)
            )


class ProductTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH and HAS_CV2, "Use the isolated forecast environment")
    def test_six_hour_radar_requires_complete_measurements(self) -> None:
        from pipeline.plains.window_data import maxima

        times = np.r_[np.arange(18, 24), np.arange(25, 32)]
        measurements = np.column_stack([times, 50 - times])
        valid, peaks = maxima(times, measurements)
        np.testing.assert_array_equal(valid, [23, 30, 31])
        np.testing.assert_array_equal(peaks, [[23, 32], [30, 25], [31, 24]])
        self.assertEqual(len(maxima(times[:5], measurements[:5])[0]), 0)
        with self.assertRaises(ValueError):
            maxima(times[::-1], measurements)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_six_hour_radar_enforces_hourly_probability_floors(self) -> None:
        from pipeline.plains.echo_window import Windows

        model = Mock(info={"products": list(products.ECHO_WINDOW)})
        model.predict.return_value = np.array([[0.25, 0.02], [0.31, 0.04]], dtype=np.float32)
        state = Windows(model)
        for h in range(8):
            core = np.full((2, 18), h, dtype=np.float32)
            hourly = {"echo_35dbz": np.array([60, 10]), "echo_45dbz": np.array([55, 8])} if h == 1 else {}
            fields = state.append(h, HOUR, core, hourly)
            if h < 6:
                self.assertFalse(fields)
            else:
                early = model.predict.call_args.args[2]
                np.testing.assert_array_equal(early, h - 6)
                np.testing.assert_allclose(fields[products.ECHO_WINDOW[0]], [60 if h == 6 else 25, 31])
                np.testing.assert_allclose(fields[products.ECHO_WINDOW[1]], [55, 8] if h == 6 else [2, 4])
        with self.assertRaises(ValueError):
            state.append(9, HOUR, core, {})
        for name in products.ECHO_WINDOW:
            self.assertEqual(products.first_hour(name), 6)

    def test_temperature_diagnostics(self) -> None:
        t = np.array([20, -8, 8, 34, -3], dtype=float)
        d = np.array([10, -16, 3, 23, -3], dtype=float)
        p = np.array([1000, 900, 945, 1005, 978], dtype=float)
        actual = wet_bulb(t, d, p)
        # Reference values from MetPy on these five measured-style parcels.
        np.testing.assert_allclose(actual, [13.998, -9.929, 5.534, 25.704, -3], atol=0.05)
        self.assertTrue(np.all((d <= actual) & (actual <= t)))
        air = np.array([15, 35, 62, 92, 100, 84], dtype=float)
        humidity = np.array([100, 65, 32, 70, 10, 90], dtype=float)
        wind = np.array([7, 3, 18, 15, 10, 10], dtype=float)
        np.testing.assert_allclose(
            apparent(air, humidity, wind), [5.01, 35, 62, 112.18, 94.12, 98.34], atol=0.01
        )
        self.assertTrue(np.isnan(apparent(air, humidity, wind * np.nan)).all())

    @unittest.skipUnless(HAS_TORCH, "Needs the training environment")
    def test_echo_intensities_are_nested_and_preserve_dry_mass(self) -> None:
        from pipeline.plains.echo_strength import COUNTS, distribution, upper_range

        groups = tuple(np.full((4, n), 1 / n) for n in COUNTS)
        echo = np.array([[0, 0], [0.4, 0.05], [0.20, 0.9], [1, 1]])
        probs = distribution(groups, echo)
        np.testing.assert_allclose(probs.sum(1), 1)
        np.testing.assert_allclose(probs[:, 4:].sum(1), echo[:, 0])
        high = np.minimum(echo[:, 0], echo[:, 1])
        np.testing.assert_allclose(probs[:, 7:].sum(1), high)
        dbz, strong = upper_range(probs).T
        self.assertTrue(np.all((dbz >= 0) & (dbz <= 65)))
        self.assertTrue(np.all((strong >= 0) & (strong <= high)))
        probs[0] = 0
        probs[0, 0] = 0.92
        probs[0, -1] = 0.08
        self.assertEqual(upper_range(probs)[0, 0], 0)

    def test_leads_temporal_windows_and_bounds(self) -> None:
        derive = products.Derive(np.zeros(1))
        state = np.array([[10, 3, -5, 0, 5, 10, 8, 70, 2, 2, 0.1, 0.2, 0.2, 0.03, 0.1, 0.1, 0, 0.9]])
        with self.assertRaises(ValueError):
            derive.surface(1, state)
        for h in range(49):
            state[0, 0] = 10 + h
            row = derive.surface(h, state)
            self.assertEqual(row.directions["wind_speed"].item(), 90)
            for key in set(products.SURFACE) - {"prob_heat", "prob_freeze"}:
                self.assertEqual(key in row.fields, h >= products.first_hour(key), (key, h))
            if h >= 6:
                self.assertAlmostEqual(row.fields["pop_6h"].item(), 60)
                self.assertAlmostEqual(row.fields["precip_6h"].item(), 0.12)
        self.assertAlmostEqual(row.fields["precip_total"].item(), 0.96)
        self.assertAlmostEqual(row.fields["temp_min_24h"].item(), 35)
        self.assertAlmostEqual(row.fields["temp_max_24h"].item(), 58)
        self.assertAlmostEqual(row.fields["temp_change_24h"].item(), 24)

    def test_no_underground_values(self) -> None:
        derive = products.Derive(np.array([100.0, 1900.0]))
        surface = np.tile(np.arange(18), (2, 1)).astype(np.float32)
        upper = np.zeros((2, 8, 5), np.float32)
        upper[..., 4] = [730, 1500, 3000, 5650, 7200, 9200, 10450, 11800]
        upper[..., 2] = 20
        row = derive.hour(0, surface, upper).fields
        self.assertEqual(row["temp_850mb"][0], 32)
        self.assertTrue(np.isnan(row["temp_850mb"][1]))
        self.assertTrue(np.isnan(row["lapse_rate_850_500"][1]))
        self.assertTrue(np.isfinite(row["shear_06km"]).all())

    def test_parcel_constraints_and_agl_shear(self) -> None:
        t = np.array([300.0, 300.0])
        p = np.array([1000.0, 1000.0])
        tl, pl = condensation(t, t - [0, 10], p)
        self.assertAlmostEqual(tl[0], t[0])
        self.assertAlmostEqual(pl[0], p[0])
        self.assertLess(pl[1], pl[0])
        ground = np.array([[1000.0, 25.0, 18.0, 5.0, 0.0, 110.0]])
        height = 7800 * np.log(1000 / PRESSURES)
        temperature = 25 - 0.0065 * height
        profile = np.stack(
            [temperature, temperature - 7, 5 + height / 100, height * 0, height + 110], axis=-1
        )[None]
        output = diagnostics(ground, profile)
        for n in (1, 3, 6):
            self.assertAlmostEqual(output[f"shear_0{n}km"].item(), 10 * n, places=4)
        for n in (1, 3):
            self.assertAlmostEqual(output[f"srh_0{n}km"].item(), 7.5 * n * 10 * 1852 / 3600, places=3)
        self.assertAlmostEqual(output["frzlvl"].item(), 25 / (0.0065 * 0.3048), places=2)
        self.assertGreaterEqual(output["cape"].item(), 0)
        self.assertLessEqual(output["cin"].item(), 0)
        self.assertTrue(0 < output["pwat"].item() < 3)

    def test_lowest_crossing_and_straight_calm_hodograph(self) -> None:
        from pipeline.plains.layers import freezing, helicity

        g = np.array([[960, -2, -5, 0, 0, 440], [960, 2, -4, 0, 0, 440]], float)
        heights = 7750 * np.log(960 / PRESSURES)
        s = np.zeros((2, len(heights), 5))
        s[..., 4] = heights + 440
        s[..., 0] = 2 - heights * 0.005
        s[0, 3:5, 0] = 5
        s[:, PRESSURES >= 960] = np.nan
        np.testing.assert_allclose(freezing(g, s), [0, 400 / 0.3048], atol=0.1)
        np.testing.assert_allclose(list(helicity(g, s).values()), 0)
        s[0, 6, 2] = np.nan
        self.assertTrue(np.isnan(helicity(g, s)["srh_03km"][0]))
        # A missing observation along a warm profile can hide a lower crossing.
        s[1, 2, 0] = np.nan
        self.assertTrue(np.isnan(freezing(g, s)[1]))


class GridTests(unittest.TestCase):
    def test_precip_type_points_legend_and_storage_follow_map_probability(self) -> None:
        from PIL import ImageColor

        from pipeline.config import COLOR_SCALES
        from pipeline.plains import phase
        from pipeline.plains.render import Maps
        from web import plains

        scales = dict(COLOR_SCALES)
        products.register_scales(scales)
        name = "precip_phase"
        codes = np.resize(
            np.array([[99, 0, 0], [100, 0, 0], [50, 700, 50], [25, 30, 65], [0, 60, 60]], "<u2"), (self.n, 3)
        )
        values = phase.category(codes)
        np.testing.assert_array_equal(values[:5], np.arange(5))
        self.assertEqual(products.first_hour(name), 1)
        w = grids.Writer(self.root / STAMP)
        with patch.dict(COLOR_SCALES, scales):
            legend = plains.legend(name, scales[name])
            image = np.asarray(Maps(self.root, w).fill(name, values, codes))[domain.mask()]
            self.assertEqual(image[0, 3], 0)
            self.assertLess(image[1, 3], image[2, 3])
            for i in range(1, 5):
                self.assertEqual(tuple(image[i, :3]), ImageColor.getrgb(legend["colors"][i]))
        with self.assertRaises(ValueError):
            w.add_phase(2, codes, values)
        with self.assertRaises(ValueError):
            w.add_phase(1, codes, values + 1)
        for h in range(1, 49):
            w.add(name, h, values)
            w.add_phase(h, codes, values)
        w.finish()
        lon, lat = grids.centers()
        r = grids.Reader(self.root, STAMP)
        point = r.point(name, 48, lat[3], lon[3])
        self.assertEqual(point["total_percent"], 12)
        self.assertEqual(point["probability_percent"], {"rain": 2.5, "snow": 3, "mix": 6.5})
        self.assertEqual(point["category"], "Ice/mix")
        self.assertEqual(phase.lookup(w.folder, self.n, 3).shape, (48, 3))
        for idx, h in ((0, 0), (0, 49), (self.n, 2), (-1, None)):
            with self.assertRaises(ValueError):
                phase.lookup(w.folder, self.n, idx, h)
        (w.folder / phase.FILE).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            r.point(name, 48, lat[3], lon[3])

    def test_plains_probability_legend_matches_render_and_keeps_other_scales(self) -> None:
        from PIL import ImageColor

        from pipeline.config import COLOR_SCALES
        from pipeline.plains.render import Maps
        from web import plains

        scales = dict(COLOR_SCALES)
        products.register_scales(scales)
        original = scales["pop_1h"].copy()
        with patch.dict(COLOR_SCALES, scales):
            renderer = Maps(self.root, grids.Writer(self.root / "legend"))
            values = np.resize(np.array([0, 0.01, 0.99, 1, 2, 4.99, 5, 10, 20, 35, 50, 65, 80, 100]), self.n)
            for name in products.REGIONAL_PROBABILITIES:
                meta = plains.legend(name, scales[name])
                self.assertEqual(meta["unit"], "%")
                self.assertEqual(meta["label"], products.LABELS[name])
                rgb = np.array([ImageColor.getrgb(color) for color in meta["colors"]])
                idx = np.searchsorted(meta["bounds"], values, side="right") - 1
                expected = rgb[idx.clip(0, len(rgb) - 1)]
                result = np.asarray(renderer.fill(name, values))
                np.testing.assert_array_equal(result[domain.mask(), :3], expected)
                self.assertTrue((result[~domain.mask(), 3] == 0).all())
            self.assertEqual(scales["pop_1h"], original)
            self.assertIs(plains.legend("rh_2m", scales["rh_2m"]), scales["rh_2m"])

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rectangle = shapely.box(-98, 40, -94, 42)
        mock = patch.object(domain, "footprint", return_value=rectangle)
        mock.start()
        self.addCleanup(mock.stop)
        for cached in (domain.mask, grids.indices, grids.centers):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.n = int(domain.mask().sum())

    def test_point_timeline_complete_only_and_period_alignment(self) -> None:
        import json
        import os

        from fastapi import HTTPException

        from web import plains

        plains._hours.cache_clear()
        self.addCleanup(plains._hours.cache_clear)
        w = grids.Writer(self.root / "plains" / "grids" / STAMP)
        for h in range(49):
            w.add("temp_2m", h, np.full(self.n, 50 + h / 2))
            w.add("dewpoint_2m", h, np.full(self.n, 34.0))
            w.add("wind_speed", h, np.full(self.n, 10 if h else 0))
            w.add("wind_speed_dir", h, np.full(self.n, 359.9 if h == 48 else 213.7))
            if h:
                w.add("precip", h, np.full(self.n, 0.001 * h))
        w.finish()
        folder = self.root / "plains" / STAMP
        (folder / "temp_2m").mkdir(parents=True)
        (folder / "temp_2m" / "f00.webp").touch()
        with (
            patch.object(plains, "RENDERED_DIR", self.root),
            patch.object(plains, "DATA_DIR", self.root),
            patch.object(grids, "zone", return_value="America/Denver"),
        ):
            with self.assertRaises(HTTPException):
                plains.timeline(STAMP, 41, -96)
            (folder / "run_meta.json").write_text("{}")
            response = plains.timeline(STAMP, 41, -96)
            data = json.loads(response.body)
            self.assertEqual(data["time_zone"], "America/Denver")
            self.assertIsNone(data["section"])
            self.assertEqual(data["series"]["precip"], [None] + [h / 1000 for h in range(1, 49)])
            self.assertEqual(data["series"]["temp_2m"], [50 + h / 2 for h in range(49)])
            self.assertEqual(data["series"]["wind_from"], [None] + [214] * 47 + [0])
            self.assertEqual(data["units"]["wind_from"], "deg")
            self.assertNotIn("cape", data["series"])
            self.assertEqual(response.body, plains.timeline(STAMP, 41, -96).body)
            self.assertEqual(plains._hours.cache_info().hits, 1)
            for lon in (-99, -93):
                with self.assertRaises(HTTPException) as caught:
                    plains.timeline(STAMP, 41, lon)
                self.assertEqual(caught.exception.status_code, 404)
            # A replaced run may never return the cached, previously complete series.
            root = w.folder / "dewpoint_2m.i16"
            root.write_bytes(root.read_bytes()[: 48 * 2 * self.n])
            stat = (folder / "run_meta.json").stat()
            os.utime(folder / "run_meta.json", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            with self.assertRaises(HTTPException) as caught:
                plains.timeline(STAMP, 41, -96)
            self.assertEqual(caught.exception.status_code, 404)

    def test_terrain_probe_suggests_only_an_available_above_ground_level(self) -> None:
        from fastapi import HTTPException

        from web import plains

        folder = self.root / "plains" / "grids" / STAMP
        w = grids.Writer(folder)
        for key in ("temp_850mb", "wind_925mb", "rh_850mb", "gh_850mb", "gh_925mb"):
            w.add(key, 0, np.full(self.n, np.nan))
        w.add("wind_925mb_dir", 0, np.full(self.n, np.nan))
        w.add("gh_700mb", 0, np.full(self.n, 3140.0))
        w.add("temp_700mb", 0, np.full(self.n, np.nan))
        w.finish()
        anchor = np.zeros((self.n, 6), "<f4")
        anchor[:, [0, 5]] = [831.6, 1588]
        anchor.tofile(folder / "anchors.f32")
        source = grids.Reader(folder.parent, STAMP)
        with patch.object(plains, "reader", return_value=source):
            for name, level in (("wind_925mb", 925), ("rh_850mb", 850), ("temp_850mb", 850)):
                with self.assertRaises(HTTPException) as caught:
                    plains.point(STAMP, 0, name, 41, -96)
                self.assertEqual(caught.exception.status_code, 404)
                self.assertEqual(caught.exception.detail, {
                    "reason": "below_ground", "level_mb": level, "above_mb": 700,
                    "pressure_mb": 831.6, "elevation_m": 1588,
                })
        self.assertIsNone(plains.terrain_gap(source, 0, "temp_700mb", 41, -96))
        self.assertIsNone(plains.terrain_gap(source, 0, "temp_850mb", 41, -99))
        self.assertIsNone(plains.terrain_gap(source, 1, "temp_850mb", 41, -96))
        self.assertIsNone(plains.terrain_gap(source, 0, "temp_2m", 41, -96))

    def test_section_agl_uses_ground_and_preserves_terrain_gaps(self) -> None:
        from pipeline.plains import profiles

        ground = np.tile([900.2, 18.0, 15.0, 7.0, -1.2, 855.0], (49, 1))
        layers = np.tile([6.0, 5.0, 4.0, -3.0, 1405.0], (49, len(PRESSURES), 1))
        layers[:, PRESSURES > 900.2] = np.nan
        layers[48, -1, 0] = -56
        layers[48, -1, 1] = -62
        from types import SimpleNamespace

        reader = SimpleNamespace(horizon=48)
        with patch.object(profiles, "column_range", return_value=(ground, layers)) as columns:
            data = profiles.section(reader, 21)
            columns.assert_called_once_with(reader, 21, 0, 49)
        self.assertEqual(data["levels_hpa"], PRESSURES.tolist())
        self.assertEqual(data["temp_c"][48][-1], -56)
        for key in ("temp_c", "rh_pct", "u_kt", "v_kt", "height_m"):
            self.assertEqual(len(data[key]), 49)
            self.assertEqual(len(data[key][0]), len(PRESSURES) + 1)
            self.assertIsNone(data[key][48][1])
        self.assertEqual(data["height_m"][0][0], 0)
        self.assertEqual(data["height_m"][0][5], 550)
        self.assertEqual(data["temp_c"][1][0], 18)

    def test_roundtrip_values_vectors_periods_and_outside_mask(self) -> None:
        w = grids.Writer(self.root / STAMP)
        for name, hours, val in (
            ("temp_2m", [0, 1, 48], 65.123),
            ("wind_speed", [1], 10),
            ("wind_speed_dir", [1], 287.88),
            ("mslp", [0], 1001.899),
            ("precip_24h", [24], 0.12345),
        ):
            for h in hours:
                w.add(name, h, np.full(self.n, val))
        w.finish()
        r = grids.Reader(self.root, STAMP)
        self.assertEqual(r.point("wind_speed", 1, 41, -96)["direction_deg"], 288)
        self.assertEqual(r.point("mslp", 0, 41, -96)["value"], 1001.9)
        self.assertEqual(r.point("precip_24h", 24, 41, -96)["period_hours"], 24)
        self.assertIsNone(r.point("temp_2m", 1, 41, -98.001))
        self.assertEqual(r.series(("temp_2m",), 41, -96)["temp_2m"], [[0, 65.12], [1, 65.12], [48, 65.12]])
        field = r.raster("temp_2m", 48)
        self.assertTrue(np.isnan(field[~domain.mask()]).all())
        np.testing.assert_allclose(field[domain.mask()], 65.12)

    def test_reject_invalid_hours_paths_missing_components_and_overflow(self) -> None:
        for run, key, h in (
            ("2025023100", "temp_2m", 0),
            ("../../foo", "temp_2m", 0),
            (STAMP, "../foo", 0),
            (STAMP, "temp_2m", -1),
            (STAMP, "mslp", 49),
        ):
            with self.assertRaises(ValueError):
                grids.validate(run, key, h)
        with self.assertRaises(ValueError):
            grids.pack("temp_2m", np.array([1000.0]))
        w = grids.Writer(self.root / STAMP)
        w.add("wind_speed", 24, np.ones(self.n))
        with self.assertRaises(ValueError):
            w.add("wind_speed", 24, np.ones(self.n))
        with self.assertRaises(ValueError):
            w.finish()
        (w.folder / "wind_speed.i16").write_bytes(b"")
        with self.assertRaises(OSError):
            w.finish()

    def test_web_api_units_headers_and_unknown_frames(self) -> None:
        import gzip
        import struct

        from fastapi import HTTPException

        from web import plains

        w = grids.Writer(self.root / "plains" / "grids" / STAMP)
        w.add("temp_500mb", 48, np.full(self.n, 14.0))
        w.finish()
        folder = self.root / "plains" / STAMP / "temp_500mb"
        folder.mkdir(parents=True)
        (folder / "f48.webp").touch()
        with patch.object(plains, "RENDERED_DIR", self.root), patch.object(plains, "DATA_DIR", self.root):
            p = plains.point(STAMP, 48, "temp_500mb", 41, -96)
            scale = plains.COLOR_SCALES["temp_500mb"]
            self.assertEqual(p["unit"], scale["unit"])
            self.assertEqual(p["value"], 14.0)
            self.assertEqual(p["valid_time"], "2026-01-02T18:00Z")
            result = plains.binary(STAMP, 48, "temp_500mb")
            self.assertEqual(result.headers["X-Grid-Projection"], "EPSG:3857")
            data = gzip.decompress(result.body)
            self.assertEqual(struct.unpack_from("<II", data), (domain.WIDTH, domain.HEIGHT))
            field = np.frombuffer(data, offset=32, dtype="<f4").reshape(domain.mask().shape)
            np.testing.assert_allclose(field[domain.mask()], -10 if p["unit"] == "°F" else 14)
            self.assertTrue(np.isnan(field[~domain.mask()]).all())
            for h, lon in ((48, -99), (47, -96), (49, -96)):
                with self.assertRaises(HTTPException) as caught:
                    plains.point(STAMP, h, "temp_500mb", 41, lon)
                self.assertEqual(caught.exception.status_code, 404)


@unittest.skipUnless(domain.OUTLINE.exists(), "Run pipeline.plains.domain to install state boundaries")
class GeographyTests(unittest.TestCase):
    @unittest.skipUnless(domain.ELEVATION.exists(), "Install the elevation raster for spatial checks")
    def test_distance_adaptive_projection_and_station_support(self) -> None:
        from pipeline.plains.interpolation import Analysis
        from pipeline.plains.records import target_ids

        ids = target_ids(catalog()["surface"])
        rows = tuple(a[::500] for a in np.where(domain.mask()))
        view = Analysis(ids, rows, upper=False)
        self.assertEqual(view.field.shape, (len(rows[0]), len(ids)))
        np.testing.assert_allclose(view.field @ np.ones(len(ids)), 1, atol=1e-6)
        take = np.array([0, 20, 50, -1, 0])
        projected = view.layout.weights.toarray()[take]
        child = view.subset(take)
        np.testing.assert_allclose(child.layout.weights.toarray(), projected, atol=1e-6)
        reconstructed = Analysis(ids, tuple(a[take] for a in rows), upper=False)
        np.testing.assert_allclose(reconstructed.field.toarray(), child.field.toarray(), atol=1e-6)
        np.testing.assert_allclose(reconstructed.layout.weights.toarray(), projected, atol=1e-6)

    def test_real_mask_and_all_verification_stations(self) -> None:
        self.assertGreater(domain.mask().sum(), 80000)
        for lat, lon in ((40.81, -96.68), (41.59, -93.62), (39.05, -95.68), (38.58, -92.17)):
            self.assertIsNotNone(grids.cell_index(lat, lon))
        for lat, lon in ((44.0, -95.0), (36.4, -100.1), (40.8, -89.3), (39.1, -104.2)):
            self.assertIsNone(grids.cell_index(lat, lon))
        for site in catalog()["surface"]:
            if site["state"] in {"NE", "IA", "KS", "MO"}:
                self.assertIsNotNone(grids.cell_index(site["lat"], site["lon"]), site["id"])


@unittest.skipUnless(HAS_CV2, "Use the isolated forecast environment for sensor checks")
class MotionTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "Use the forecast environment for echo tracking")
    def test_tracking_preserves_clear_air_and_missing_pixels(self) -> None:
        import torch

        from pipeline.plains.motion import projected
        from pipeline.plains.tracking import EchoState, Refinement, Tracker

        dry = np.full((103, 157), -32.0, np.float32)
        flow = np.zeros((*dry.shape, 2), np.float32)
        obs = dry.copy()
        obs[44:59, 64:79] = 30
        obs[20:26, 10:16] = np.nan
        old = obs.copy()
        old[48:52, 69:73] = np.nan
        scene = EchoState(old, obs, flow, np.float64(21.5))
        net = Tracker()
        tracker = Refinement(net, {"selected": [1, 3], "intensity": [0.60, 0.50, 0.0]})
        np.testing.assert_allclose(
            tracker.predict(scene, 1), projected(scene.current, flow, 1), equal_nan=True
        )
        with torch.no_grad():
            net.body[-1].bias[2] = 50
        field = tracker.predict(scene, 1)
        self.assertTrue(np.isnan(field[23, 12]) and np.isnan(field[50, 70]))
        self.assertEqual(field[60, 70], -32)
        self.assertAlmostEqual(field[53, 70], 33.6, places=4)
        self.assertAlmostEqual(tracker.predict(scene, 3)[53, 70], 30)
        with self.assertRaises(ValueError):
            tracker.predict(scene, 4)

    @unittest.skipUnless(HAS_TORCH, "Use the forecast environment for echo tracking")
    def test_tracker_gate_requires_matched_cells_and_both_thresholds(self) -> None:
        from pipeline.plains.train_tracking import acceptable

        baseline = {"csi": 0.25, "events": 6000, "fss": 0.4, "forecast_frequency_ratio": 0.74}
        updated = dict(baseline, csi=0.27, fss=0.42, forecast_frequency_ratio=0.90)
        trial = {
            "scans": 900,
            "matched_motion": 0.998,
            "motion_only": {"20": baseline, "35": baseline},
            "movement": {"20": updated, "35": updated},
        }
        self.assertTrue(acceptable(trial))
        self.assertFalse(acceptable(dict(trial, matched_motion=0.92)))
        for downgrade in ({"csi": 0.22}, {"fss": 0.39}, {"forecast_frequency_ratio": 1.48}):
            trial["movement"]["35"] = dict(updated, **downgrade)
            self.assertFalse(acceptable(trial))

    def test_translation_and_expiry(self) -> None:
        from pipeline.plains.motion import Nowcast, Scene, projected, velocity

        field = np.full((144, 144), -32.0, np.float32)
        field[55:75, 50:70] = 36.0
        shifted = np.roll(field, 3, axis=1)
        flow = velocity(field, shifted, minutes=20, width=45, smoothing=11.0)
        self.assertAlmostEqual(np.median(flow[57:73, 54:70, 0]), -3.0, delta=0.5)
        moved = projected(shifted, flow, 1)
        self.assertGreater(moved[65, 76], 30.0)
        self.assertLess(moved[65, 54], 5.0)
        frame = Scene(field, np.empty(0), {"coverage": 1.0, "goes": {}})
        self.assertEqual(Nowcast(None, frame).fields(1), {})
        self.assertEqual(Nowcast(frame, frame).fields(4), {})

    def test_future_sensor_frames_and_broken_archives_rejected(self) -> None:
        import json

        from pipeline.plains import motion

        when = observations.instant(HOUR)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scan.npz"
            info = {
                "time": when.isoformat(),
                "radar": {"KDMX": {"end": observations.instant(HOUR + 1).isoformat()}},
                "goes": {},
                "coverage": 1.0,
            }
            np.savez(path, dbz=np.ones((2, 2)), abi=np.ones((2, 2, 2)), metadata=json.dumps(info))
            with self.assertRaisesRegex(ValueError, "timestamp"):
                motion.Scene.load(path, when)
            info["radar"]["KDMX"]["end"] = when.isoformat()
            np.savez(path, dbz=np.ones((2, 2)), abi=np.ones((2, 2, 2)), metadata=json.dumps(info))
            with self.assertRaisesRegex(ValueError, "location"):
                motion.Scene.load(path, when)
            path.write_bytes(b"PK\003\004truncated")
            with patch.object(motion, "snapshot", return_value=path), self.assertLogs(motion.LOG, "WARNING"):
                self.assertEqual(motion.scenes(when), (None, None))

    def test_scoring_uses_only_observed_locations(self) -> None:
        from pipeline.plains.verify_motion import echo_counts, echo_scores

        actual = np.full((50, 50), 40.0)
        forecast = actual.copy()
        forecast[:25] = 0
        inside = np.zeros_like(actual, dtype=bool)
        inside[25:] = True
        scores = echo_scores(echo_counts(forecast, actual, inside))["35"]
        self.assertEqual(scores["events"], 1250)
        self.assertEqual(scores["csi"], 1.0)
        self.assertAlmostEqual(scores["fss"], 1.0)


class IntervalSnowTests(unittest.TestCase):
    def test_interval_reports_ignore_depth_and_all_non_reading_codes(self) -> None:
        from pipeline.plains.interval_reports import extract

        record = "2024-01-12 12:00:00"
        text = (
            "station,utc_valid,SFQRZZZ,SFQRZZ,SFQFZZZ,SFDRZZZ,SDIRZZZ\n"
            f"DSXI4,{record},3.1,,8,9,15\n"
            f"DMX,{record},,1.4,3,4,7\n"
            f"GRWN1,{record},,,9,10,12\n"
            f"DVNI4,{record},1.2,1.5,2,2,10\n"
            f"UNKNOWN,{record},8,,2,3,4\n"
        )
        self.assertEqual(extract(text), [("DSXI4", record, "3.1"), ("DMX", record, "1.4")])
        with self.assertRaises(ValueError):
            extract("station,utc_valid,SFQFZZZ,SDIRZZZ\n")

    def test_interval_reports_gate_completeness_timing_and_conflicts(self) -> None:
        from pipeline.plains.interval_reports import qualify

        start = datetime(2024, 1, 1, tzinfo=UTC)
        rows = [("DMX", start + timedelta(hours=i * 6), 0.0) for i in range(124)]
        self.assertFalse(qualify(rows[:106]))
        rows[5] = "DMX", rows[5][1], 0.0001
        rows[7] = "DMX", rows[7][1] + timedelta(minutes=10), 1.6
        rows[8] = "DMX", rows[8][1] - timedelta(minutes=11), 1.7
        rows[9] = "DMX", rows[9][1], 0.45
        rows.append(("DMX", rows[10][1], 0.2))
        valid = {stamp: (value, exact) for _, stamp, value, exact in qualify(rows)}
        self.assertEqual(len(valid), 121)
        self.assertEqual(valid[rows[5][1]], (0, True))
        self.assertEqual(valid[start + timedelta(hours=42)], (1.6, False))
        self.assertNotIn(start + timedelta(hours=48), valid)
        self.assertNotIn(start + timedelta(hours=54), valid)
        self.assertNotIn(start + timedelta(hours=60), valid)

    def test_six_hour_interval_probabilities_are_nested(self) -> None:
        from pipeline.plains.snow_interval import NAMES, SnowInterval, features

        rng = np.random.default_rng(142)
        weather = rng.random((12, 6, 18), dtype=np.float32)
        x = features(weather, 9)
        n = x.shape[1]
        model = SnowInterval(
            np.zeros(n),
            np.ones(n),
            rng.standard_normal((n + 1, 2)) / 10,
            np.zeros((18, 12, 4, 2)),
            {"products": list(NAMES)},
        )
        history = list(weather.transpose(1, 0, 2))
        self.assertEqual(model.fields(history[:5], 5), {})
        with self.assertRaises(ValueError):
            model.fields(history[:5], 7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "interval.npz"
            model.save(path)
            out = SnowInterval.load(path).fields(history, 9)
            model.rates = model.rates[:1]
            model.save(path)
            with self.assertRaises(ValueError):
                SnowInterval.load(path)
        self.assertTrue((out[NAMES[0]] >= out[NAMES[1]]).all())
        np.testing.assert_allclose(np.column_stack(list(out.values())), model.predict(x) * 100, atol=1e-5)


class RangeTests(unittest.TestCase):
    def test_ordered_and_capped_bounds_after_final_surface_changes(self) -> None:
        from pipeline.plains.ranges import limits, report

        weather = np.zeros((2, 3, 18), np.float32)
        weather[..., 0] = 60
        weather[..., 1] = 59
        weather[..., 4] = 1
        steps = np.ones((2, 3, 2, 3), np.float32)
        steps[:] = [[4, 1, 6], [2, 8, 5]]
        result = limits(weather, steps)
        self.assertEqual(result.shape, (2, 3, 2, 3))
        np.testing.assert_array_equal(result[0, 0], [[56, 56, 0], [62, 62, 6]])
        y = np.array([0, 1, 2, 3, 4, np.nan])
        lo = np.ones_like(y)
        hi = lo * 3
        score = report(lo, hi, y, (lo - 4, hi + 4))
        self.assertEqual((score["n"], score["score"], score["coverage"]), (5, 6, 0.6))
        self.assertEqual((score["below"], score["above"], score["skill"]), (0.2, 0.2, 0.4))
        with self.assertRaises(ValueError):
            report(hi, lo, y)

    def test_ranges_select_fields_and_validate_weights(self) -> None:
        from pipeline.plains.ranges import P90, SHAPES, Ranges

        weights = [np.zeros(shape, np.float32) for shape in SHAPES]
        weights[-1][:] = [1, 0, 0, 1, 0, 1]
        active = np.array([0, 0, 1], np.float32)
        model = Ranges(np.zeros(58, np.float32), np.ones(58, np.float32), weights, active, {})
        model.info["products"] = model.products()
        a = np.ones((4, 18), np.float32)
        xy = np.ones((len(a), 3), np.float32)
        hour = np.full(len(a), 48)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ranges.npz"
            model.save(path)
            other = Ranges.load(path)
            d = other.predict(HOUR + hour, hour, xy, a, a)
            np.testing.assert_allclose(d[:, :, 0], P90)
            self.assertTrue((d[:, 1, 2] > d[:, 0, 2]).all())
            fields = other.fields(HOUR + 48, 48, xy, a, a, a)
            self.assertEqual(set(fields), {"wind_speed_p10", "wind_speed_p90"})
            self.assertTrue((fields["wind_speed_p10"] == 0).all())
            with self.assertRaises(ValueError):
                other.fields(HOUR, 0, xy, a, a, a)
            model.gain[0] = 0.5
            model.save(path)
            with self.assertRaises(ValueError):
                Ranges.load(path)
            model.gain[0] = 0
            model.scale[3] = 0
            model.save(path)
            with self.assertRaises(ValueError):
                Ranges.load(path)

    @unittest.skipUnless(HAS_TORCH, "Requires the historical forecast reader")
    def test_exclude_future_and_overlapping_intervals(self) -> None:
        from pipeline.plains import ranges, train_ranges

        samples = np.ones(32, ranges.SAMPLES)
        samples["valid"] = HOUR
        samples["lead"] = 48
        dev = samples.copy()
        dev["valid"] += 48
        with self.assertRaises(ValueError):
            train_ranges.fit(samples, dev, 91, 2)
        dev["valid"] += 1
        x = train_ranges.inputs(dev)
        dev["truth"] += 20
        np.testing.assert_array_equal(x, train_ranges.inputs(dev))
        model = train_ranges.fit(samples, dev, 91, 2)
        train_ranges.select(model, dev)
        self.assertEqual(model.products(), [])

    @unittest.skipUnless(HAS_TORCH, "Requires the historical forecast reader")
    def test_verification_uses_only_pairs_with_initial_and_final_observations(self) -> None:
        from pipeline.plains import ranges, verify_joint

        data = {
            "leads": [6],
            "init": np.ones((1, 4, 9)),
            "obs": np.ones((1, 1, 4, 9)),
            "pred": np.ones((1, 1, 4, 18)),
            "distances": np.ones((1, 1, 4, 2, 3)),
        }
        data["init"][0, 0, 0] = np.nan
        data["obs"][0, 0, 1, 0] = np.nan
        data["obs"][0, 0, 2, 0] = 4
        result = {"by_hour": {"6": {"temp_f": {}}}, "method": {}}
        model = Mock(spec=ranges.Ranges, gain=np.array([1, 0, 1]))
        verify_joint.score_ranges(data, result, model)
        row = result["by_hour"]["6"]
        self.assertEqual(set(row["ranges"]), {"temp_2m", "wind_speed"})
        self.assertEqual(row["ranges"]["temp_2m"]["n"], 2)
        self.assertEqual(row["ranges"]["wind_speed"]["n"], 4)
        self.assertEqual(row["temp_f"]["p10_p90_coverage"], 0.5)
        self.assertIn("reference_score", row["ranges"]["temp_2m"])


@unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment for learning checks")
class LearningTests(unittest.TestCase):
    def test_short_term_response_uses_only_earlier_fixed_predictions_of_this_version(self) -> None:
        from pipeline.plains import feedback, immediate

        ids = np.array([0, 1])
        weather = np.zeros((len(feedback.LEADS), 2, 18), np.float32)
        weather[..., 0] = 90
        fixed = np.full((len(weather), 2, len(feedback.LINEAR)), 40, np.float32)
        fixed[0, 1, 0] = 42
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for age, version in ((0, "active"), (1, "active"), (3, "earlier"), (-2, "active")):
                feedback.remember(HOUR - age, version, weather, weather, folder, core=fixed)
            feedback.file_at(HOUR - 6, folder).write_bytes(b"broken")
            with patch.object(
                immediate, "cached", return_value=np.full((2, len(immediate.SURFACE)), 43)
            ) as reports:
                errors, meta = immediate.past(HOUR, "active", ids, folder)
                self.assertEqual(reports.call_count, 1)
                self.assertEqual(reports.call_args.args[1], HOUR)
                self.assertEqual(meta["ages"], [1])
                self.assertEqual(meta["pairs"], 2)
                np.testing.assert_array_equal(errors[0, 0, :, 0], [3, 1])
                self.assertTrue(np.isnan(errors[0, 1:]).all())
                self.assertTrue(np.isnan(errors[1:]).all())
            fixed[0, 0, 0] = np.inf
            with self.assertRaises(ValueError):
                feedback.remember(HOUR, "active", weather, weather, folder, core=fixed)

    def test_short_term_replay_matches_live_inputs_across_block_boundary(self) -> None:
        from pipeline.plains import feedback, immediate, train_immediate
        from pipeline.plains.reforecast import HOURS

        ids = np.array([0, 1, 2])
        replay = Mock(ids=ids, start=HOUR - 48, end=HOUR + 4)
        rng = np.random.default_rng(38)
        block = rng.standard_normal((52, len(HOURS), 3, 18)).astype(np.float16)
        block[48:] = np.inf
        replay.blocks.return_value = [(HOUR - 48, HOUR, block[:48]), (HOUR, HOUR + 4, block[48:])]
        observations = rng.standard_normal((52, 3, len(immediate.SURFACE))).astype(np.float16)
        observations[46:, 2, 1] = np.nan

        def surface(start: int, end: int) -> np.ndarray:
            self.assertLessEqual(end, HOUR)
            return observations[start - HOUR + 48 : end - HOUR + 49]

        with (
            patch.object(train_immediate, "locations", return_value=(ids, None)),
            patch.object(train_immediate, "surface_history", side_effect=surface),
        ):
            [(_, expected, y)] = list(train_immediate.cases(replay, np.array([HOUR]), targets=False))
            self.assertIsNone(y)

        def cached(name: str, t: int, shape: tuple) -> np.ndarray:
            self.assertLessEqual(t, HOUR)
            return observations[t - HOUR + 48]

        with tempfile.TemporaryDirectory() as root, patch.object(immediate, "cached", side_effect=cached):
            for age in np.unique(immediate.OFFSETS):
                f = block[48 - age, 1:]
                feedback.remember(HOUR - int(age), "v", f, f, Path(root), core=f[..., feedback.LINEAR])
            live_error, stats = immediate.past(HOUR, "v", ids, Path(root))
        self.assertEqual(stats["issues"], len(np.unique(immediate.OFFSETS)))
        actual = immediate.features(live_error[None], immediate.nearby(ids))
        np.testing.assert_allclose(expected, actual, atol=1e-6)
        self.assertTrue(np.isfinite(actual).all())

    def test_short_term_weights_physics_and_zero_response_when_missing(self) -> None:
        from pipeline.plains import immediate as model

        rng = np.random.default_rng(841)
        w = {k: rng.normal(0, 0.5, shape).astype(np.float32) for k, shape in model.SHAPES.items()}
        w["mix"].fill(0.65)
        w["gain"].fill(1)
        fitted = model.Immediate(w, {})
        x = np.zeros((2, 3, model.CHANNELS, model.WIDTH), np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "params.npz"
            fitted.save(path)
            fitted = model.Immediate.load(path)
        self.assertTrue((fitted.predict(x) == 0).all())
        x.fill(3)
        knots = fitted.predict(x)
        delta = model.expand(knots, np.arange(49))
        self.assertTrue((abs(delta) <= model.CAP + 1e-5).all())
        np.testing.assert_allclose(delta[:, model.KNOTS], knots, atol=1e-6)
        self.assertFalse(delta[:, 0].any())
        self.assertFalse(delta[:, 27:].any())
        obs = np.zeros((3, 18), np.float32)
        obs[:, :2] = 32
        obs[:, 2:6] = [3, 4, 5, 6]
        after = model.apply(obs, np.array([-5, 3, -7, -7, 7]))
        self.assertTrue((after[:, 0] == after[:, 1]).all())
        self.assertTrue((np.hypot(after[:, 2], after[:, 3]) <= after[:, 4] + 1.0e-5).all())
        self.assertTrue((after[:, 4] <= after[:, 5]).all())
        np.testing.assert_allclose(after[:, 6], model.CAP[-1])
        w["gain"][0, 0] = 1.1
        with self.assertRaises(ValueError):
            model.Immediate(w, {}).validate()

    def test_gust_calibration_preserves_total_mass_and_threshold_order(self) -> None:
        from pipeline.plains.gusts import (
            BINS,
            CUTOFFS,
            calibrated,
            fields,
            redistribute,
        )

        p = np.random.default_rng(312).dirichlet(np.ones(BINS), 20).astype(np.float32)
        p = np.concatenate((p, np.eye(BINS, dtype=np.float32)))
        co = np.array([[0.6, 1.1], [0.2, 0.9]], np.float32)
        updated = redistribute(p, co)
        np.testing.assert_allclose(updated.sum(1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(updated[-BINS:], p[-BINS:])
        self.assertTrue((updated >= 0).all())
        before, after = fields(p), fields(updated)
        conditional = before[:, 2:].copy()
        conditional[:, 1] /= conditional[:, 0].clip(1e-12)
        corrected = calibrated(conditional, co)
        corrected[:, 1] *= corrected[:, 0]
        np.testing.assert_allclose(after[:, 2:], corrected, atol=1e-6)
        self.assertTrue(np.all(after[:, 2] >= after[:, 3]))
        self.assertTrue(np.all(after[:, 0] <= after[:, 1]))
        for left, right in zip((0, *CUTOFFS), (*CUTOFFS, BINS)):
            ratio = updated[:20, left:right] / p[:20, left:right]
            self.assertLess(float(np.ptp(ratio, axis=1).max()), 1e-5)

    def test_gust_quantiles_and_converted_event_edges_are_nested(self) -> None:
        from pipeline.plains.gusts import BINS, CUTOFFS, GustModel, GustNet, fields
        from pipeline.plains.precip_cases import WIDTH

        self.assertEqual(CUTOFFS, (35, 44))
        for name in products.GUSTS:
            self.assertEqual(products.first_hour(name), 1)
        peaks = np.eye(BINS, dtype=np.float32)[[0, 34, 35, 43, 44, 70]]
        y = fields(peaks)
        np.testing.assert_array_equal(y[:, 2], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(y[:, 3], [0, 0, 0, 0, 1, 1])
        self.assertTrue((y[:, 1] >= y[:, 0]).all())
        np.testing.assert_allclose(y[:, 0], np.array([0, 34, 35, 43, 44, 70]) * observations.KT_MPH)
        model = GustModel(GustNet(WIDTH).eval(), {"products": ["gust_p90", "gust_ge40"]})
        sample = np.zeros((7, WIDTH), np.float32)
        sample[:, 25] = [1, 3, 6, 12, 18, 24, 48]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gusts.pt"
            model.save(path)
            restored = GustModel.load(path)
            before = model.predict(sample)
            after = restored.maps(sample)
            self.assertEqual(sorted(after), ["gust_ge40", "gust_p90"])
            np.testing.assert_allclose(before[:, 1], after["gust_p90"])
            np.testing.assert_allclose(before[:, 2] * 100, after["gust_ge40"])

    def test_air_network_observation_path_matches_training_and_uses_only_inputs(self) -> None:
        import torch

        from pipeline.plains.air import (
            HOURS,
            NEARBY,
            AirNet,
            inputs,
            summarize,
            tensors,
        )

        stations = catalog()
        ns, na = (len(stations[k]) for k in ("surface", "balloons"))
        rng = np.random.default_rng(830)
        surface = rng.normal(size=(2, len(LAGS), ns, 16)).astype(np.float32)
        upper = np.full((2, 3, na, 8, 5), np.nan, np.float32)
        surface[1] = np.nan
        window = Window(np.array([HOUR, HOUR + 7]), surface, upper)
        archive = summarize(surface[:, NEARBY].reshape(-1, ns, 16)).reshape(2, len(HOURS), na, -1)
        train = tensors(window.hours, window.age, upper, archive)
        live = inputs(window)
        for first, second in zip(train, live, strict=True):
            torch.testing.assert_close(first, second, equal_nan=True)
        # Fields from the gauge and sky condition codes outside this model's
        # predictor list must never enter the temperature and wind network.
        surface[..., 8] = 300
        surface[..., 12:] = -800
        for a, b in zip(live, inputs(window), strict=True):
            torch.testing.assert_close(a, b, equal_nan=True)
        with torch.inference_mode():
            prediction = AirNet().eval()(*live)
        self.assertEqual(tuple(prediction.shape), (2, 6, na, 8, 5))
        self.assertTrue(torch.isfinite(prediction).all())
        rich = inputs(window, gradients=True)
        torch.testing.assert_close(live[1], rich[1][..., : live[1].shape[-1]])
        with torch.inference_mode():
            baseline = AirNet().eval()
            torch.testing.assert_close(baseline(*live), baseline(*rich))
            self.assertTrue(torch.isfinite(AirNet(gradients=True).eval()(*rich)).all())
            self.assertTrue(torch.isfinite(AirNet(gradients=True, steering=True).eval()(*rich)).all())

    def test_steering_is_upstream_and_layer_loss_needs_paired_levels(self) -> None:
        import torch

        from pipeline.plains.air import upstream_shift
        from pipeline.plains.train_air import layer_errors

        wind = torch.zeros(1, 2, 8, 5)
        wind[0, 1, 3, 2:4] = torch.tensor([25.0, -30.0])
        offset = upstream_shift(wind)
        self.assertEqual(tuple(offset.shape), (1, 4, 2, 2))
        self.assertEqual(torch.count_nonzero(offset), 2)
        self.assertLess(offset[0, 2, 1, 0], -0.8)
        self.assertGreater(offset[0, 2, 1, 1], 1.0)
        target = torch.full_like(wind, torch.nan)
        target[0, 0, 1, 0] = 10.0
        f = torch.zeros_like(wind, requires_grad=True)
        self.assertEqual(layer_errors(f, target).item(), 0.0)
        target[0, 0, 3, 0] = -13.0
        target[0, 1, 0, 1] = 17.0
        loss = layer_errors(f, target)
        loss.backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertLess(f.grad[0, 0, 1, 0], 0.0)
        self.assertGreater(f.grad[0, 0, 3, 0], 0.0)
        self.assertLess(f.grad[0, 1, 0, 1], 0.0)
        self.assertEqual(torch.count_nonzero(f.grad), 3)

    def test_air_contrasts_do_not_turn_missing_values_into_a_front(self) -> None:
        from pipeline.plains.air import SUMMARY, summarize

        n = len(catalog()["surface"])
        data = np.full((3, n, 16), 20, np.float32)
        data[1, ::3, :4] = np.nan
        data[1, 1::2, 4:] = np.nan
        data[2] = np.nan
        result = summarize(data, gradients=True)
        np.testing.assert_allclose(result[..., SUMMARY:], 0, atol=0.0001)
        lon = np.array([s["lon"] for s in catalog()["surface"]])
        data[0, :, 0] = (lon + 97) + 60
        slopes = summarize(data, gradients=True)[0, :, SUMMARY]
        self.assertGreater(np.median(slopes), 0.02)

    def test_air_objective_masks_partial_profiles_and_calm_vectors(self) -> None:
        import torch

        from pipeline.plains.network import A_OFFSET
        from pipeline.plains.train_air import moisture_and_flow

        truth = torch.tensor(A_OFFSET, dtype=torch.float32).repeat(2, 6, 3, 1, 1)
        truth[..., 2:4] = 0
        guess = truth.clone().requires_grad_(True)
        truth[0] = torch.nan
        truth[1, :, :, 0, 1] -= 5
        truth[1, :, :, 3, 3] += 8
        loss = moisture_and_flow(guess, truth)
        self.assertGreater(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(guess.grad).all())
        self.assertEqual(guess.grad[0].abs().sum(), 0)
        self.assertGreater(guess.grad[1, ..., 1].abs().sum(), 0)
        self.assertGreater(guess.grad[1, ..., 3].abs().sum(), 0)

    def test_air_adjustments_are_constrained_and_do_not_change_core(self) -> None:
        from pipeline.plains.air import combine
        from pipeline.plains.network import A_OFFSET

        x = np.tile(np.array(A_OFFSET, np.float32), (2, 6, 3, 1, 1))
        before = x.copy()
        blend = np.full((8, 5), 0.30, np.float32)
        result = combine(x, x + 3, np.array([2, 13]), blend, np.full(8, 0.20), np.zeros((8, 2)))
        np.testing.assert_allclose(result[..., 0], before[..., 0] + 0.9, rtol=1e-5)
        np.testing.assert_array_equal(x, before)
        for j in (0, 1):
            direction = np.arctan2(result[j, ..., 2], result[j, ..., 3])
            expected = np.arctan2(before[j, ..., 2] + 0.9, before[j, ..., 3] + 0.9)
            np.testing.assert_allclose(direction, expected, rtol=1e-5)
        with self.assertRaises(ValueError):
            combine(x * 0, x * 0, np.array([2, 13]), blend, np.zeros(8), np.zeros((8, 2)))

    def test_launch_verification_masks_terrain_and_direction_errors(self) -> None:
        from pipeline.plains.verify_columns import measured, vector_metrics

        ground = np.array([[910.0, 20.0, 10.0, 4.0, 3.0, 850.0]])
        dz = 7700 * np.log(910 / PRESSURES)
        t = 20 - 0.0065 * dz
        values = np.stack([t, t - 5, t * 0 + 4, t * 0 + 3, 850 + dz], -1)[None]
        result = measured(ground, values)
        self.assertTrue(np.isnan(result["level_height_m"][0, 0]))
        self.assertEqual(result["level_wind_kt"][0, 1], 5)
        wind = np.array([[3.0, 4.0], [0, -5], [0, 6.0]])
        prior = wind.copy()
        prior[-1, 1] = np.nan
        stats = vector_metrics(wind, -wind, prior)
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["mae"], 10)
        self.assertEqual(stats["previous_mae"], 0)

    @unittest.skipUnless(domain.OUTLINE.exists() and domain.ELEVATION.exists(), "Install geography first")
    def test_spatial_calibration_is_causal_bounded_and_matches_single_hour(self) -> None:
        from pipeline.plains.calibration import Calibration
        from pipeline.plains.local_bias import CAP, Correction, Layout, fit, locations

        ids, centers = locations()
        n = len(ids)
        leads = np.array([0, 1, 6, 24, 48])
        times = np.arange(8) * 13 + HOUR
        x = np.ones((len(times), len(leads), n, 18), np.float32)
        x[..., 0], x[..., 1], x[..., 9], x[..., 10:] = 55, 32, 4, 0.1
        x[..., 4:6] = 8
        obs = x[..., :7].copy()
        obs[..., 0] += 1.2
        sample = {"pred": x, "obs": obs, "leads": leads, "times": times, "ids": ids}
        chosen = times < times[-2]
        initial = fit(sample, chosen)
        obs[-2:] += 20
        repeat = fit(sample, chosen)
        np.testing.assert_array_equal(initial.local, repeat.local)
        np.testing.assert_array_equal(initial.common, repeat.common)
        c = Calibration.identity()
        c.spatial = initial
        layout = Layout.make(centers)
        with self.assertRaises(ValueError):
            c.apply(x, leads)
        result = c.apply(x, leads, times[:, None] + leads, layout)
        np.testing.assert_array_equal(result[:, 0], x[:, 0])
        self.assertGreater(float(np.mean(result[:, 1:, :, 0])), 55.5)
        for j, lead in enumerate(leads):
            frame = c.apply(x[0, j], lead, times[0] + lead, layout)
            np.testing.assert_allclose(frame, result[0, j], atol=1e-5)
        layout.prepare(initial)
        chosen_sites = np.array([4, 2, 8])
        quick = c.apply(x[:, :, chosen_sites], leads, times[:, None] + leads, layout.subset(chosen_sites))
        np.testing.assert_allclose(quick, result[:, :, chosen_sites], atol=1e-5)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.npz"
            c.save(path)
            other = Calibration.load(path)
            np.testing.assert_allclose(other.apply(x, leads, times[:, None] + leads, layout), result)
        initial.common[1:, 0, 0] = 500
        clipped = c.apply(x, leads, times[:, None] + leads, layout)
        self.assertLessEqual(float(clipped[..., 0].max()), 55 + CAP[0])
        initial.local[0, 1, 0, 0] = 1
        with self.assertRaises(ValueError):
            Correction.load(vars(initial))

    def test_adaptation_causality_caps_and_rejection(self) -> None:
        from pipeline.plains import feedback

        issue = np.arange(HOUR - 14 * 24, HOUR)
        points = np.stack([np.linspace(-97, -93, 32), np.linspace(38, 40, 32)], axis=-1)
        size = (len(issue), len(feedback.LEADS), len(points), len(feedback.FIELDS))
        baseline = np.zeros(size, np.float32)
        baseline[..., 0] = 70
        baseline[..., 1] = 55
        baseline[..., 5:] = 0.1
        observed = baseline.copy()
        # A recent frequency shift alone cannot enable probability adjustments.
        observed[..., len(feedback.LINEAR) :] = 1
        observed[..., 0] += 5
        observed[..., 1] -= 3
        observed[issue > HOUR - feedback.HOLD, ..., 1] = 58
        data = feedback.Cases(issue, baseline, observed)
        learn = feedback.learn(HOUR, data, points)
        np.testing.assert_array_equal(learn.odds, 0)
        self.assertGreater(learn.shifts[48, 0, 0], 1.0)
        self.assertLessEqual(np.max(np.abs(learn.shifts[..., 0])), feedback.CAP[0])
        self.assertEqual(np.max(np.abs(learn.shifts[..., 1])), 0.0)
        observed[data.valid > HOUR] = -200
        masked = feedback.learn(HOUR, data, points)
        np.testing.assert_array_equal(masked.shifts, learn.shifts)
        np.testing.assert_array_equal(masked.odds, learn.odds)
        self.assertEqual(masked.info, learn.info)
        self.assertEqual(feedback.learn(HOUR, None, points).info["adopted"], 0)
        observed[:] = np.nan
        self.assertEqual(feedback.learn(HOUR, data, points).info["adopted"], 0)

    def test_rolling_learning_local_contrast_and_missing_stations(self) -> None:
        from pipeline.plains import feedback

        points = np.stack([np.linspace(-96.9, -96.5, 20), np.linspace(40, 40.4, 20)], axis=1)
        ts = HOUR + np.arange(-720, 0)
        x = np.zeros((len(ts), len(points), 5), np.float32)
        y = np.full_like(x, 1.0)
        y[:, 0, 0] = 3.0
        y[:, 1, 0] = np.nan
        coef = feedback.local_coefficients(x, y, ts, HOUR, feedback.kernel(points))
        self.assertGreater(coef[0, 0, 0], 1.0)
        self.assertGreater(coef[1, 0, 0], 0.0)
        self.assertLess(coef[1, 0, 0], 0.5)
        self.assertLess(coef[2, 0, 0], 0.5)
        with self.assertRaises(ValueError):
            feedback.local_coefficients(x, y, ts + 2, HOUR, feedback.kernel(points))

    def test_local_verification_is_paired_and_keeps_the_issue_baseline(self) -> None:
        import json

        from pipeline.plains import feedback

        issue = np.array([HOUR - 3, HOUR - 2, HOUR - 1])
        shape = (len(issue), len(feedback.LEADS), 3, len(feedback.FIELDS))
        original = np.full(shape, 0.25, np.float32)
        original[..., 0] = 63
        observed = np.zeros(shape, np.float32)
        observed[..., 0] = 61
        observed[0, 0, 1, 5] = 1
        observed[1, 0, 1, 5] = np.nan
        issued = original.copy()
        issued[..., 0] = 60
        initial = np.full((3, 3, len(feedback.LINEAR)), 57, np.float32)
        initial[0, 1, 0] = np.nan
        observed[2, 0, 2, 0] = 65
        data = feedback.Cases(issue, original, observed, issued, initial)
        scores = feedback.state_scores(data, HOUR, np.array(["NE", "NE", "KS"]))
        self.assertEqual(set(scores), {"all", "NE", "KS"})
        self.assertEqual(set(scores["all"]["temperature"]), {"1"})
        row = scores["NE"]["temperature"]["1"]
        self.assertEqual((row["n"], row["runs"]), (5, 3))
        self.assertEqual((row["issued"], row["before"], row["persistence"], row["bias"]), (1, 2, 4, -1))
        self.assertEqual(scores["all"]["temperature"]["1"]["issued"], 1.5)
        rain = scores["NE"]["wet_hour"]["1"]
        self.assertEqual((rain["n"], rain["events"], rain["forecast"]), (5, 1, 0.25))
        self.assertEqual(rain["issued"], 0.1625)
        self.assertNotIn("persistence", rain)
        json.dumps(scores, allow_nan=False)

    def test_recent_uses_matching_release_and_no_future_observations(self) -> None:
        from pipeline.plains import feedback

        forecast = np.full((len(feedback.LEADS), 2, 18), 0.5, np.float32)
        with tempfile.TemporaryDirectory() as temp, patch.object(live, "LIVE", Path(temp)):
            folder = Path(temp) / "learning"
            initial = np.full((2, len(feedback.LINEAR)), 34.0, np.float32)
            initial[1, 0] = np.nan
            feedback.remember(HOUR - 1, "v2", forecast, forecast, folder, initial=initial)
            feedback.remember(HOUR - 2, "old", forecast, forecast, folder)
            feedback.file_at(HOUR - 4, folder).write_bytes(b"PK\003\004corrupt")
            obs = np.zeros((len(catalog()["surface"]), 16))
            live.merge("surface", HOUR, obs)
            live.merge("surface", HOUR + 1, obs + 1.0)
            with self.assertLogs(feedback.LOG, "WARNING"):
                cases = feedback.recent(HOUR, "v2", np.arange(2), folder)
            self.assertEqual(cases.issue.tolist(), [HOUR - 1])
            np.testing.assert_array_equal(cases.initial[0], initial)
            self.assertTrue(np.isfinite(cases.actual[0, 0]).all())
            self.assertTrue(np.isnan(cases.actual[0, 1:]).all())
            self.assertEqual(feedback.recent_scores(cases, HOUR), {})
            forecast[0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                feedback.remember(HOUR, "v2", forecast, forecast, folder)

    def test_event_missingness_calibration_and_physical_constraints(self) -> None:
        from pipeline.plains.calibration import Calibration, event_truth

        y = np.zeros((4, 16), np.float32)
        y[:, 8] = [0, 0.01, 0.4, np.nan]
        np.testing.assert_allclose(event_truth(y, None, 10), [0, 1, 1, np.nan])
        result = Calibration.identity()
        f = np.zeros((2, 2, 18), np.float32)
        f[..., 9] = 2
        f[..., 1] = 10
        f[..., 2:4] = [3, 4]
        f[..., 10] = 0.5
        out = result.apply(f, np.array([1, 48]))
        self.assertTrue((out[..., 1] <= out[..., 0]).all())
        self.assertTrue((out[..., 5] >= out[..., 4]).all())
        self.assertTrue((out[..., 4] >= 5).all())
        self.assertTrue((out[..., 17] >= out[..., 10]).all())
        result.shift[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.npz"
            result.save(path)
            with self.assertRaises(ValueError):
                Calibration.load(path)

    def test_reference_record_gaps_preserve_utc_hours(self) -> None:
        from pipeline.plains.verify_reference import readings

        line = b"94995 20251231 1800 20251231 1200 2.622 -96.57 40.85 10.0 9.9 10.2 9.5 25.4\n"
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "reference.txt"
            file.write_bytes(line + bytes(len(line)) + line.replace(b"1800", b"2000"))
            with self.assertLogs("pipeline.plains.verify_reference", "WARNING"):
                meta, times, samples = readings(file)
            self.assertEqual(meta["wban"], "94995")
            np.testing.assert_array_equal(times, [HOUR, HOUR + 2])
            np.testing.assert_allclose(samples[0], [50.0, 1.0])
            file.write_bytes(line + bytes(3) + line)
            with self.assertRaises(ValueError):
                readings(file)

    def test_all_hour_network_and_weights_roundtrip(self) -> None:
        import torch

        from pipeline.plains.network import PlainsNet, batch
        from pipeline.plains.records import N_COEF, coordinates
        from pipeline.plains.training import restore, save

        sites = catalog()
        surface, radios = (coordinates(sites[k]) for k in ("surface", "balloons"))
        normals = np.zeros((len(surface), 2, N_COEF), np.float32)
        network = PlainsNet(surface, radios, normals, adaptive=True, evolve=True, depth=1).eval()
        win = Window(
            np.array([HOUR]),
            np.full((1, len(LAGS), len(surface), 16), np.nan, np.float32),
            np.full((1, 3, len(radios), 8, 5), np.nan, np.float32),
        )
        queries = torch.arange(4)
        x = batch(win, np.arange(49))
        with torch.inference_mode(), tempfile.TemporaryDirectory() as temp:
            f, p = network(x, queries)
            self.assertEqual(f.shape, (1, 49, 4, 18))
            self.assertEqual(p.shape, (1, 6, len(radios), 8, 5))
            self.assertTrue(torch.isfinite(f).all() and torch.isfinite(p).all())
            path = Path(temp) / "own.pt"
            save(network, path, {"split": HOUR})
            reloaded, info = restore(path)
            self.assertEqual(info["split"], HOUR)
            torch.testing.assert_close(reloaded(x, queries)[0], f)


@unittest.skipUnless(HAS_TORCH and HAS_CV2, "Use the isolated forecast environment")
class PublicationTests(unittest.TestCase):
    def test_partial_map_failure_is_never_discoverable_and_retry_succeeds(self) -> None:
        from contextlib import ExitStack
        from types import SimpleNamespace

        from pipeline.plains import publish

        release = SimpleNamespace(manifest={"version": "test-only"})
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            for key, dest in {
                "PRIVATE": root,
                "PUBLIC": root / "public",
                "GRIDS": root / "grids",
                "FEEDBACK": root / "feedback",
                "IS_LIVE": False,
            }.items():
                stack.enter_context(patch.object(publish, key, dest))
            stack.enter_context(patch.object(publish.Release, "load", return_value=release))
            stage = stack.enter_context(patch.object(publish, "stage"))

            def render(now: int, weights: object, work: Path, dest: Path, refresh: bool) -> tuple:
                (work / "grids").mkdir()
                dest.mkdir()
                (dest / "run_meta.json").write_text("{}")
                fields = np.zeros((12, 2, 18))
                return {}, fields, fields, np.zeros((2, 5)), np.zeros((12, 2, 5))

            stage.side_effect = RuntimeError("interrupted")
            with self.assertRaises(RuntimeError):
                publish.publish(HOUR)
            self.assertFalse((publish.PUBLIC / STAMP).exists())
            self.assertFalse((publish.GRIDS / STAMP).exists())
            self.assertEqual(list((publish.PUBLIC / ".staging").iterdir()), [])
            orphan = publish.GRIDS / STAMP
            orphan.mkdir()
            (orphan / "stale").touch()
            stage.side_effect = render
            result = publish.publish(HOUR)
            self.assertTrue((result / "run_meta.json").is_file())
            self.assertTrue(orphan.is_dir())
            self.assertFalse((orphan / "stale").exists())
            self.assertEqual(publish.publish(HOUR), result)
            self.assertEqual(stage.call_count, 2)

    def test_public_preview_requires_the_exact_manifest(self) -> None:
        from pipeline.plains import release

        trial = {"version": "sample", "preview": True, "files": {"one.pt": "digest"}}
        with tempfile.TemporaryDirectory() as folder, patch.object(release, "ROOT", Path(folder)):
            self.assertFalse(release.public_preview(trial))
            pin = Path(folder) / "public-preview.sha256"
            pin.write_text(release.preview_digest(trial) + "\n")
            self.assertTrue(release.public_preview(dict(reversed(list(trial.items())))))
            self.assertFalse(release.public_preview(dict(trial, files={"one.pt": "different"})))
            self.assertFalse(release.public_preview(dict(trial, version="newer")))
            pin.write_bytes(b"\xff")
            self.assertFalse(release.public_preview(trial))

    def test_trial_artifacts_cannot_reach_production(self) -> None:
        from types import SimpleNamespace

        from pipeline.plains import publish

        release = SimpleNamespace(
            manifest={"version": "test", "preview": True}, calibration=SimpleNamespace(cutoff=HOUR - 1000)
        )
        with patch.object(publish, "IS_LIVE", True), self.assertRaisesRegex(ValueError, "preview"):
            publish.stage(HOUR, release, Path("."), Path("."), True)


class RoadObservationTests(unittest.TestCase):
    def test_only_recent_air_reports_before_cutoff(self) -> None:
        from pipeline.plains import rwis

        station, old, partial = (p["id"] for p in rwis.REGISTRY["IA"][:3])
        csv = (
            "station,obtime,tmpf,dwpf\n"
            f"{station},2025-12-31 17:34:00,27,19\n"
            f"{station},2025-12-31 17:56:00,25,18\n"
            f"{station},2025-12-31 17:56:01,50,25\n"
            f"{station},2025-12-31 18:00:01,62,50\n"
            f"{old},2025-12-31 17:29:59,29,24\n"
            f"{partial},2025-12-31 17:50:00,36,55\n"
            "OTHER,2025-12-31 17:52:00,75,52\n"
        )
        out = np.full((1, len(rwis.STATIONS), 3), np.nan, np.float32)
        rwis.decode(csv.encode(), "IA", HOUR, HOUR + 1, out)
        np.testing.assert_allclose(out[0, rwis.OFFSETS["IA", station]], [25, 18, 4])
        self.assertFalse(np.isfinite(out[0, rwis.OFFSETS["IA", old]]).any())
        self.assertEqual(np.isfinite(out[..., 0]).sum(), 2)
        self.assertTrue(np.isnan(out[0, rwis.OFFSETS["IA", partial], 1]))
        with self.assertRaises(ValueError):
            rwis.decode(csv.replace("tmpf", "pavement").encode(), "IA", HOUR, HOUR + 1, out)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_road_response_is_zero_at_airports_in_gaps_and_after_expiry(self) -> None:
        from pipeline.plains.road_adjustment import (
            AIRPORTS,
            CAP,
            INPUTS,
            MAX_LEAD,
            SITES,
            Adjustment,
            Correction,
            anomalies,
        )

        t = np.array([HOUR])
        weather = np.zeros((1, len(AIRPORTS), 4), np.float32)
        weather[..., :2] = [38, 31]
        data = np.full((1, len(SITES), 3), np.nan, np.float32)
        points = np.vstack([AIRPORTS[:4], SITES[:8]])
        model = Adjustment(
            np.zeros((len(SITES), 11, 2), np.float32),
            np.ones((len(SITES), 2), np.float32),
            np.ones((MAX_LEAD + 1, INPUTS, 2), np.float32),
            np.ones((MAX_LEAD + 1, 2), np.float32),
            {},
        )
        no_feed = Correction(model, weather, data, t, points)
        np.testing.assert_array_equal(no_feed.features, 0)
        data[:] = [41, 34, 10]
        data[0, :3] = [[81, 70, 10], [41, 35, 31], [41, 35, -1]]
        self.assertTrue(np.isnan(anomalies(data, weather[:, : len(SITES), :2])[0, :3]).all())
        adjustment = Correction(model, weather, data, t, points)
        np.testing.assert_array_equal(adjustment.features[0, :4], 0)
        field = np.zeros((len(points), 18), np.float32)
        field[:, :2] = [38, 31]
        field[:, 9] = 1
        field[:, 11] = 0.05
        np.testing.assert_array_equal(no_feed.apply(field, 0), field)
        np.testing.assert_array_equal(adjustment.apply(field, MAX_LEAD + 1), field)
        result = adjustment.apply(field, 1)
        self.assertTrue((result[4:, 0] > 38).any())
        self.assertTrue((abs(result[:, :2] - field[:, :2]) <= CAP).all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roads.npz"
            model.save(path)
            np.testing.assert_array_equal(Adjustment.load(path).coef, model.coef)
            model.gain[0, 0] = 2
            model.save(path)
            with self.assertRaises(ValueError):
                Adjustment.load(path)


class LightningTests(unittest.TestCase):
    def test_only_complete_packet_windows_are_accepted(self) -> None:
        from datetime import timedelta

        from pipeline.plains.lightning import packets

        cutoff = observations.instant(HOUR)
        prefix = "GLM-L2-LCFA/2025/365/17/"

        def stamp(t: datetime) -> str:
            return t.strftime("%Y%j%H%M%S") + "0"

        def listing(missing: int = -1) -> bytes:
            rows = []
            for index in range(32):
                if index == missing:
                    continue
                t = cutoff - timedelta(seconds=620 - index * 20)
                end = stamp(t + timedelta(seconds=20))
                file = f"OR_GLM-L2-LCFA_G19_s{stamp(t)}_e{end}_c{end}.nc"
                rows.append(f"<Key>{prefix}{file}</Key>")
            return ("<Result>" + "".join(rows) + "</Result>").encode()

        selected = packets(listing(), prefix, 19, cutoff)
        self.assertEqual(len(selected), 30)
        self.assertIn("_e" + stamp(cutoff) + "_", selected[-1])
        self.assertEqual(packets(listing(12), prefix, 19, cutoff), [])
        self.assertEqual(packets(listing(), prefix, 16, cutoff), [])

    def test_legacy_lightning_packets_cover_a_complete_earlier_window(self) -> None:
        from pipeline.plains import lightning

        t = datetime(2021, 5, 2, 6, tzinfo=UTC)
        prefix = "GLM-L2-LCFA/2021/122/05/"

        def stamp(x: datetime) -> str:
            return x.strftime("%Y%j%H%M%S%f")[:14]

        def listing(skip: int = 0, extra: float = 0.4) -> bytes:
            keys = []
            for delay in range(640, 0, -20):
                if delay == skip:
                    continue
                start = t - timedelta(seconds=delay)
                end = stamp(start + timedelta(seconds=20 + extra))
                keys.append(f"<Key>{prefix}OR_GLM-L2-LCFA_G16_s{stamp(start)}_e{end}_c{end}.nc</Key>")
            return ("<Result>" + "".join(keys) + "</Result>").encode()

        self.assertEqual(lightning.packets(listing(), prefix, 16, t), [])
        selected = lightning.packets(listing(), prefix, 16, t, early=True)
        self.assertEqual(len(selected), 31)
        self.assertIn("_s" + stamp(t - timedelta(seconds=40)), selected[-1])
        self.assertEqual(lightning.packets(listing(160), prefix, 16, t, early=True), [])
        self.assertEqual(lightning.packets(listing(extra=0), prefix, 16, t, early=True), [])
        self.assertEqual(lightning.packets(listing(extra=1), prefix, 16, t, early=True), [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.npz"
            meta = {"keys": selected, "points": np.array([[-97, 39, -20]]), "valid": int(t.timestamp())}
            np.savez(path, lag=30, **meta)
            self.assertEqual(lightning.load(path, t)[1], selected)
            np.savez(path, lag=0, **meta)
            with self.assertRaises(ValueError):
                lightning.load(path, t)

    def test_neighborhood_range_and_quiet_observation(self) -> None:
        from pipeline.plains.lightning import WIDTH, features, nearby

        sites = np.array([[-95.0, 40.0], [-95.0, 40.35], [-95.0, 40.38]])
        points = np.array([[-95.0, 40.0, -45.0]])
        np.testing.assert_array_equal(nearby(points, sites), [1, 1, 0])
        self.assertEqual(features(points, sites).shape, (len(sites), WIDTH))
        empty = np.empty((0, 3))
        self.assertFalse(nearby(empty, sites).any())
        self.assertTrue(np.isfinite(features(empty, sites)).all())

    @unittest.skipUnless(HAS_TORCH and HAS_CV2, "Use the isolated forecast environment")
    def test_lightning_skill_thresholds(self) -> None:
        from pipeline.plains.train_sensor import direct_check

        scores = {
            str(h): {"flash_40km": {"starts": 200, "reference": 0.04, "brier": 0.033, "n": 10000}}
            for h in (1, 6, 24, 48)
        }
        self.assertTrue(direct_check(scores, "flash_40km"))
        scores["48"]["flash_40km"]["brier"] = 0.05
        self.assertFalse(direct_check(scores, "flash_40km"))


@unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
class PrecipitationTests(unittest.TestCase):
    def test_precipitation_echo_requires_a_complete_scan_and_retains_type_mix(self) -> None:
        from pipeline.plains import phase

        arrays = tuple(np.zeros(shape, np.float32) for shape in phase.ECHO_SHAPES)
        arrays[1][:] = 1
        arrays[2][-38, 0] = arrays[4][0, 0] = arrays[6][0, 0] = 1
        arrays[-1][:] = [1, 0.5, 0]
        echo = phase.EchoEffect(arrays)
        model = phase.Phase(
            tuple(np.zeros(s, np.float32) for s in phase.SHAPES),
            {"radar": {"gains": echo.gains.tolist()}},
            echo,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phase.npz"
            model.save(path)
            echo = phase.Phase.load(path).echo
        p = np.array([[0.06, 0.03, 0.01]] * 4, np.float32)
        core = np.full((4, 18), 0.3, np.float32)
        img = np.ones((3, 4, 38), np.float32)
        img[0, 2, 31] = np.nan
        img[0, 3, 0] = 0
        observed = p.copy()
        self.assertEqual(echo.apply(observed, 1, HOUR, core, core, img), 3)
        np.testing.assert_array_equal(observed[2:], p[2:])
        self.assertTrue((observed[:2] > p[:2]).all())
        ratios = observed / observed.sum(1, keepdims=True)
        np.testing.assert_allclose(ratios, np.array([[0.6, 0.3, 0.1]] * 4), atol=1e-6)
        for h in (0, 3, 4, 48):
            unchanged = p.copy()
            self.assertEqual(echo.apply(unchanged, h, HOUR, core, core, img), 0)
            np.testing.assert_array_equal(unchanged, p)
        arrays[-1][1] = 1.1
        with self.assertRaises(ValueError):
            phase.EchoEffect(arrays)

    def test_radar_join_pins_station_valid_time_and_lead(self) -> None:
        from pipeline.plains.train_phase import Examples
        from pipeline.plains.train_phase_radar import Observed

        sample = Examples(
            np.zeros((3, 12)),
            np.array([2, 1, 0]),
            np.array([1, 2, 3]),
            np.array([HOUR + 1, HOUR + 2, HOUR + 3]),
            np.array([0, 1, 1]),
        )
        scans = Observed(
            np.arange(4),
            np.array([0, 2, 1, 1]),
            np.array([HOUR + 3, HOUR + 1, HOUR + 2, HOUR + 2]),
            np.array([3, 1, 3, 2]),
            np.array([1, 0, 1, 0]),
        )
        i, x = scans.align(sample)
        np.testing.assert_array_equal(i, [0, 2])
        np.testing.assert_array_equal(x, [1, 0])
        scans.target[1] = 3
        with self.assertRaises(ValueError):
            scans.align(sample)

    def test_type_probabilities_and_display_counts_include_misses(self) -> None:
        from pipeline.plains.phase import encode, probabilities
        from pipeline.plains.train_phase import map_counts

        prob = probabilities(
            np.array([[0, 0, 0], [0, -1000, 0], [1000, -1000, 1000], [-1000, 1000, 1000]], np.float32)
        )
        np.testing.assert_array_equal(encode(prob), [[125, 125, 250], [250, 250, 0], [0, 1000, 0], [0, 0, 0]])
        rng = np.random.default_rng(9425)
        rows = rng.dirichlet(np.ones(3), size=20000).astype(np.float32)
        self.assertTrue(np.all(encode(rows).sum(1) == 1000))
        for bad in ([-0.1, 0.3, 0.1], [0.5, 0.3, 0.3], [0.1, np.nan, 0]):
            with self.assertRaises(ValueError):
                encode(np.array([bad]))
        report = map_counts(np.array([0, 1, 1, 1, 2, 2, 3, 3]), np.array([2, 0, 1, 4, 1, 2, 3, 4]))
        self.assertEqual(report["mapped"], 7)
        self.assertEqual(report["dry_mapped"], 1)
        self.assertEqual(report["blank_wet"], 1)
        self.assertEqual(report["unclear_wet"], 2)
        self.assertEqual(report["visible_correct"], 3)
        self.assertEqual(report["visible_mix"], 1)

    def test_gauge_hundredths_missing_and_watch_for_ice(self) -> None:
        from pipeline.plains.precip_cases import labels

        reports = np.full((6, 16), np.nan, np.float16)
        reports[:5, 8] = [0, 0.01, 0.09, 0.1, 0.5]
        reports[5, 14] = 1
        data = labels(reports.astype(np.float32), np.full(6, np.nan))
        np.testing.assert_array_equal(
            data[:5, [0, 6, 7]], [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
        )
        self.assertTrue(np.isnan(data[5, [0, 1, 4, 6, 7]]).all())
        self.assertEqual(data[5, 5], 1)

    def test_gradients_constant_and_wind_convergence(self) -> None:
        from pipeline.plains.interpolation import xy
        from pipeline.plains.precip import gradients, project

        lon, lat = np.meshgrid(np.linspace(-98, -96, 9), np.linspace(39, 41, 9))
        coords = np.column_stack((lon.ravel(), lat.ravel()))
        smooth, dx, dy = gradients(coords, coords[[40, 10]])
        base = np.column_stack((np.ones(len(coords)), -xy(coords) / 100)).astype(np.float32)[None]
        self.assertTrue(np.allclose(project(smooth, base)[..., 0], 1))
        self.assertTrue(np.allclose(project(dx, base)[..., 0], 0, atol=1e-6))
        self.assertTrue(np.allclose(project(dy, base)[..., 0], 0, atol=1e-6))
        self.assertTrue((project(dx, base)[..., 1] < -0.15).all())
        self.assertTrue((project(dy, base)[..., 2] < -0.15).all())

    def test_nested_rain_probability_and_depth(self) -> None:
        from pipeline.plains.precip import Precipitation, PrecipNet

        net = Precipitation(PrecipNet(5), np.zeros((49, 5), np.float32), {})
        base = np.zeros((2, 18), np.float32)
        base[:, 10:12] = [[0.9, 0.021], [0.5, 0.18]]
        prediction = np.ones((2, 8), np.float32) * 0.9
        updated, events = net.update(24, base, prediction)
        np.testing.assert_array_equal(updated[:, 10:12], base[:, 10:12])
        self.assertTrue((events[:, 1] <= base[:, 10]).all())
        self.assertTrue((events[:, 2] <= events[:, 1]).all())
        minimum = 0.01 * base[:, 10] + 0.09 * events[:, 1] + 0.4 * events[:, 2]
        self.assertTrue((minimum <= base[:, 10] * base[:, 11] + 1e-6).all())

    def test_ineligible_events_and_unsupported_leads(self) -> None:
        from pipeline.plains.precip import DIRECT, NAMES
        from pipeline.plains.train_precip import eligibility

        scores = {
            str(h): {k: {"n": 100000, "events": 120, "brier": 0.0009, "reference": 0.001} for k in NAMES[5:]}
            for h in [1, 6, 24, 48]
        }
        self.assertEqual(eligibility(scores), list(DIRECT))
        scores["48"]["ice"]["events"] = 30
        scores["24"]["tenth"]["brier"] = 0.0011
        self.assertEqual(eligibility(scores), [])


class GroundObservationTests(unittest.TestCase):
    def test_depth_cutoff_age_and_independent_rain_intervals(self) -> None:
        from pipeline.plains import ground

        raw = np.array(
            [
                (HOUR - 28, 0, 4, 0.05),
                (HOUR - 4, 0, 6, 0.10),
                (HOUR - 3, 0, 12, 0.4),
                (HOUR - 30, 1, 3, 0.05),
                (HOUR - 5, 1, 4, 0.20),
                (HOUR - 28, 2, 3, 0.05),
                (HOUR - 6, 3, 0, np.nan),
                (HOUR + 12, 3, 14, 0.75),
            ],
            dtype=ground.FORMAT,
        )
        times = np.array([HOUR - 6, HOUR])
        snapshots = ground.snapshots(raw, times, 4)
        np.testing.assert_allclose(snapshots[1, 0, [0, 1, 2, 5]], [np.log(7), 1, 0.1, 4])
        self.assertTrue(np.isnan(snapshots[1, 1, 2]))
        self.assertTrue(np.isnan(snapshots[1, 2]).all())
        self.assertEqual(snapshots[1, 3, 0], 0)
        self.assertEqual(snapshots[1, 3, 5], 6)
        self.assertTrue(np.isnan(snapshots[1, :, 3:5]).all())
        no_later = raw[raw["time"] <= HOUR - 4]
        np.testing.assert_equal(ground.snapshots(no_later, times, 4), snapshots)

    def test_station_clock_missing_and_trace_depth(self) -> None:
        from pipeline.plains import ground

        catalog = ([("KS", "AAA", 0, 0, "America/Chicago")], None, "sample")
        with patch.object(ground, "inventory", return_value=catalog):
            raw = ground.parse(
                (
                    b"nwsli,date,time,high_F,low_F,precip,snow_inch,snowd_inch\n"
                    b"AAA,2025-12-31,07 AM,,,0.2,0,0.0001\n"
                    b"AAA,2025-06-15,07 AM,,,0,0,\n"
                    b"AAA,2025-11-02,01 AM,,,0,0,6\n"
                    b"UNKNOWN,2025-12-31,07 AM,,,0.7,0,6\n"
                ),
                "KS",
            )
        self.assertEqual(len(raw), 2)
        self.assertEqual(raw[0]["time"], HOUR - 5)
        self.assertEqual(raw[0]["depth"], 0)
        self.assertTrue(np.isnan(raw[1]["depth"]))
        self.assertEqual(raw[1]["time"] % 24, 12)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_no_missing_ground_correction_and_snow_trajectory(self) -> None:
        from pipeline.plains import ground
        from pipeline.plains.ground_response import project
        from pipeline.plains.snowpack import PathFeatures, Snow, SnowNet

        positions = np.column_stack((np.linspace(-97, -94, 84), np.linspace(38, 42, 84)))
        raw = np.full((2, len(positions), 6), np.nan, np.float32)
        with patch.object(ground, "inventory", return_value=(None, positions, None)):
            s, r = project(positions[:2], raw)
        self.assertFalse(s.any() or r.any())
        path = PathFeatures(np.zeros((2, 34), np.float32))
        values = np.ones((2, 16), np.float32)
        zero = path.append(0, values)
        self.assertTrue(np.isfinite(zero).all())
        self.assertEqual(zero.shape, (2, 76))
        self.assertEqual(path.append(1, values, np.array([1])).shape, (1, 76))
        with self.assertRaises(ValueError):
            path.append(3, values)
        snow = Snow(SnowNet(zero.shape[1]).eval(), {})
        out = snow.predict(zero)
        self.assertTrue((out[:, 1] <= out[:, 0]).all())
        self.assertTrue((out >= 0).all())


class CityDataTests(unittest.TestCase):
    def test_reference_city_values_are_exact_in_state_grid_points(self) -> None:
        import json

        from pipeline.plains.cities import CITIES, CityValues

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "temp_2m").mkdir()
            live = grids.Writer(folder / STAMP)
            city = CityValues()
            self.assertEqual(len(CITIES), len(city.cells))
            calculated = np.linspace(-20, 30, live.cells, dtype=np.float32)
            calculated[city.cells[1]] = np.nan
            city.record("temp_2m", 48, live.add("temp_2m", 48, calculated))
            city.write(folder, STAMP)
            live.finish()
            data = json.loads((folder / "temp_2m" / "cities.json").read_text())
            reader = grids.Reader(folder, STAMP)
            self.assertEqual(data["run"], STAMP)
            self.assertEqual(data["unit"], "°F")
            for (_, lat, lon), number in zip(data["cities"], data["frames"]["48"], strict=True):
                point = reader.point("temp_2m", 48, lat, lon)
                self.assertEqual(number, point and point["value"])


class SeasonalReferenceTests(unittest.TestCase):
    def test_no_unreported_dry_hours_in_training_target_eligibility(self) -> None:
        from pipeline.plains.records import gauge_targets

        first = observations.hour(datetime(2024, 2, 1, tzinfo=UTC))
        n = 29 * 24
        src = np.full((n + 31 * 24, 3, 16), np.nan, np.float32)
        src[:, :, 0] = 42
        src[:n, 0, 8] = 0
        src[:15, 1, 8] = 0.05
        src[n:, 1, 8] = 0
        src[: 24 * 13, 2, 8] = 1
        src[24 * 13 :, 2, 0] = np.nan
        src[:34, 0, 8] = np.nan
        valid = gauge_targets(src, first)
        self.assertTrue(valid[:n, 0].all())
        self.assertFalse(valid[:n, 1].any())
        self.assertTrue(valid[n:, 1].all())
        self.assertFalse(valid[n:, 0].any() or valid[:, 2].any())
        src[34, 0, 8] = np.nan
        self.assertFalse(gauge_targets(src, first)[:n, 0].any())
        self.assertTrue(np.isnan(src[24, 1, 8]))

    def test_event_bins_survive_leap_day_and_sparse_gauges(self) -> None:
        from pipeline.plains import seasonal

        t = np.array(
            [
                observations.hour(datetime.fromisoformat(d))
                for d in ("2024-02-29T23:00Z", "2024-03-01T00:00Z", "2025-03-01T02:00Z", "2026-01-01T00:00Z")
            ]
        )
        np.testing.assert_array_equal(seasonal.slot(t), [15, 16, 16, 0])
        values = np.zeros((4, 16), np.float16)
        values[:, 8] = [np.nan, 0.1, 0.09, 1]
        np.testing.assert_array_equal(seasonal.observed(values, "rain_ge010"), [np.nan, 1, 0, 1])
        y = np.column_stack([np.arange(70) % 2, np.full(70, np.nan)])
        times = 24 * np.arange(len(y))
        pred = np.nan_to_num(y)
        base = np.full_like(y, 0.5)
        a = seasonal.skill(times, y, pred, base)
        self.assertEqual((a["n"], a["events"], a["brier_skill"]), (70, 35, 1.0))
        self.assertEqual(a["interval95"], [1.0, 1.0])
        self.assertLess(seasonal.skill(times, y, 1 - pred, base)["brier_skill"], 0)

    def test_freezing_fit_and_thermal_inputs(self) -> None:
        from pipeline.plains import freezing

        x = np.zeros((64, 87), np.float32)
        x[:, 25] = np.arange(len(x)) % 48 + 1
        x[:, 0] = np.linspace(0, 60, len(x))
        x[:, 1] = x[:, 0] - 3
        x[:, 9] = 4
        x[:, 79:81] = 1
        transformed = freezing.design(x)
        self.assertEqual(transformed.shape, (64, freezing.WIDTH))
        c = freezing.coefficients(transformed, (x[:, 0] < 32).astype(np.float32), 0.1)
        p = freezing.predict(x, {"weights": [c, c]})
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        self.assertGreater(p[:20].mean(), p[-20:].mean())
        with self.assertRaises(ValueError):
            freezing.predict(x, {"weights": [c]})
        with self.assertRaises(ValueError):
            freezing.design(x[:, :36])


@unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
class ComponentTests(unittest.TestCase):
    def test_image_adjustment_keeps_background_elsewhere(self) -> None:
        from unittest.mock import Mock

        from pipeline.plains.fusion import CHANNELS, Fusion

        module = Mock()
        module.weights = np.zeros((49, len(CHANNELS["radar"])), np.float32)
        module.weights[1, 0] = 0.5
        module.predict.return_value = (np.array([0]), np.ones((1, len(CHANNELS["radar"])), np.float32) * 0.8)
        base = np.zeros((2, 18), np.float32)
        base[:, 10] = 0.2
        bg = base.copy()
        bg[:, 10] = 0.3
        context = Fusion({"radar": module}, HOUR, {"radar": np.empty((1, 2, 38))})
        context.apply(0, base)
        fields, _, _ = context.apply(1, base, background=bg)
        self.assertIs(module.predict.call_args.args[2], base)
        np.testing.assert_allclose(fields[:, 10], [0.5, 0.3])
        np.testing.assert_allclose(base[:, 10], 0.2)
        np.testing.assert_allclose(bg[:, 10], 0.3)
        self.assertIs(Fusion({}, HOUR, {}).apply(1, base, background=bg)[0], bg)

    def test_component_periods_gauges_and_exact_weights(self) -> None:
        from pipeline.plains.interpolation import SURFACE_PROJECTION
        from pipeline.plains.records import GAUGE_QC
        from pipeline.plains.release import check_verification

        files = {"calibration.npz": "a", "terrain.npy": "b", "precip.pt": "c", "base.pt": "d"}
        meta = {
            "files": files,
            "members": ["base.pt"],
            "softness": 0.4,
            "evaluation": {
                "first": observations.instant(HOUR).isoformat(),
                "last": observations.instant(HOUR + 24 * 10).isoformat(),
            },
        }
        train = {
            "start": HOUR - 1000,
            "end": HOUR - 500,
            "selection": False,
            "members": ["z"],
            "gauge_qc": [GAUGE_QC],
            "trained_until": HOUR - 1001,
            "projection": SURFACE_PROJECTION,
        }
        selection = dict(
            train,
            start=HOUR - 500,
            end=HOUR - 24,
            selection=True,
            terrain="b",
            calibration="a",
            members=["d"],
            softness=0.4,
        )
        info = {"train": train, "selection": selection, "products": ["prob_ice"]}
        test = {"precip": {"first": HOUR, "end": HOUR + 24 * 11, "model": "c", "products": ["prob_ice"]}}
        check_verification(meta, "precip", "precip.pt", info, test)
        for bad in (
            {"members": ["wrong"]},
            {"end": HOUR + 1},
            {"gauge_qc": []},
            {"start": HOUR - 501},
            {"selection": False},
        ):
            with self.assertRaises(ValueError):
                check_verification(
                    meta, "precip", "precip.pt", dict(info, selection=dict(selection, **bad)), test
                )
        for bad in ({"products": []}, {"model": "wrong"}, {"first": HOUR - 50}, {"end": HOUR + 4}):
            with self.assertRaises(ValueError):
                check_verification(meta, "precip", "precip.pt", info, {"precip": dict(test["precip"], **bad)})


class PeakSourceTests(unittest.TestCase):
    def test_reject_conflicting_peaks_and_known_misparsed_minutes(self) -> None:
        from pipeline.plains import gust_archive

        stamp = observations.hour(datetime(2025, 7, 29, 5, tzinfo=UTC))
        stations = np.array([0, 1])
        series = np.array([[10, 12], [13.8, 14]], np.float32)
        with (
            tempfile.TemporaryDirectory() as home,
            patch.object(gust_archive, "catalog", return_value={"surface": [{"id": "ALO"}, {"id": "OTH"}]}),
            patch.object(gust_archive, "DIRECT", Path(home)),
            patch.object(
                gust_archive, "maxima", side_effect=[series.copy(), np.array([[10, 11], [np.nan, 14]])]
            ),
            self.assertLogs(gust_archive.LOG, level="WARNING"),
        ):
            result = gust_archive.verified_maxima(stamp - 1, stamp + 1, stations)
        np.testing.assert_equal(result, np.array([[10, np.nan], [np.nan, 14]]))


@unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
class RegionalCorrectionTests(unittest.TestCase):
    def test_gradient_and_profile_features_have_consistent_axes(self) -> None:
        from pipeline.plains.surface_response import features

        x = np.zeros((1, 87), np.float32)
        x[0, [0, 1, 2, 3, 6, 7]] = [42, 20, -7, 4, 5, 30]
        x[0, 32:36] = [44, 25, 4, 50]
        x[0, [43, 48]] = [-1, 2]
        result = features(x)
        np.testing.assert_array_equal(result[:, :87], x)
        np.testing.assert_array_equal(result[0, 87:], [-2, -5, 1, -20, -1, 7])
        with self.assertRaises(ValueError):
            features(x[:, :86])

    def test_even_national_response_samples(self) -> None:
        from pipeline.plains.train_response import sample_indices

        size = 1080 * 14
        rows = sample_indices(15, size, 7)
        self.assertTrue((np.diff(rows) > 0).all())
        np.testing.assert_array_equal(np.bincount(rows // size), [size // 7] * 15)
        for i in (0, size):
            np.testing.assert_array_equal(np.sort(rows[i : i + size] % size), np.arange(size))
        np.testing.assert_array_equal(sample_indices(4, 13, 7), np.arange(0, 52, 7))
        np.testing.assert_array_equal(sample_indices(4, 14, 1), np.arange(56))
        with self.assertRaises(ValueError):
            sample_indices(4, 14, 0)
        with self.assertRaises(ValueError):
            sample_indices(4, 14, 6)

    def test_require_consistency_and_guard_larger_errors(self) -> None:
        from pipeline.plains.train_response import SUBSETS, choose

        v = np.ones(9)
        weeks = np.ones((4, 9))
        prior = (v, v, v * 0, weeks)
        mse = v * 0.99
        mse[0] = 1.02
        bias = np.zeros(9)
        bias[2] = 0.06
        cases = weeks * 0.97
        cases[0:2, 6] = 1.001
        score = choose(prior, (v * 0.98, mse, bias, cases), SUBSETS)
        np.testing.assert_array_equal(score > 0, [False, True, False, False, False, True, False, True, True])

    def test_surface_response_round_trip_caps_and_disabled_hours(self) -> None:
        from pipeline.plains.surface_response import CAP, SurfaceNet, SurfaceResponse

        source = SurfaceResponse(SurfaceNet().eval(), np.zeros((49, 9), np.float32), {})
        source.gain[12:] = 0.5
        data = np.zeros((3, 87), np.float32)
        data[:, 25] = [0, 12, 48]
        state = np.zeros((3, 18), np.float32)
        state[:, :9] = [40, 31, 2, 3, 8, 12, 14, 50, 8]
        state[:, 9:12] = [4, 0.45, 0.15]
        state[:, 17] = 0.8
        leads = np.array([0, 12, 48])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "surface.pt"
            source.save(path)
            model = SurfaceResponse.load(path)
            result = model.apply(leads, state, data)
            np.testing.assert_array_equal(result[0], state[0])
            self.assertTrue((np.abs(result[:, :9] - state[:, :9]) <= 0.5 * CAP + 1e-5).all())
            np.testing.assert_array_equal(result[:, 9:], state[:, 9:])
            with self.assertRaises(ValueError):
                model.apply(4, state, data)
            model.gain[0, 1] = 0.25
            model.save(path)
            with self.assertRaises(ValueError):
                SurfaceResponse.load(path)

    def test_incremental_scores_use_aligned_pairs(self) -> None:
        from pipeline.plains.verify_joint import SurfaceScores

        truth = np.ones((1, 48, 2, 16), np.float32)
        truth[0, 0, 0, 0] = np.nan
        truth[..., 9] = 30
        initial = np.ones((1, 48, 2, 18), np.float32)
        initial[..., 7] = 20
        changed = initial.copy()
        changed[:, 24:, :, 7] = 25
        scores = SurfaceScores()
        scores.add(truth, initial, changed)
        row = scores.report()
        self.assertEqual(row["1-3"]["temperature"]["n"], 5)
        for k in ("mae", "rmse"):
            self.assertEqual(row["25-48"]["sky"][k + "_before"], 10)
            self.assertEqual(row["25-48"]["sky"][k + "_after"], 5)


class BuoyObservationTests(unittest.TestCase):
    def test_offshore_means_use_only_station_instruments_and_right_closed_hours(self) -> None:
        from pipeline.plains.buoys import parse

        raw = b"""#YY MM DD hh mm WDIR WSPD GST PRES ATMP WTMP DEWP PTDY
#yr mo dy hr mn deg m/s m/s hPa degC degC degC hPa
2025 12 31 23 50 350 8.0 99 1011 9 24 3 -20
2026 01 01 00 00 010 8.0 99 1013 11 25 6 20
2026 01 01 00 10 999 99.0 99 9999 999 25 MM 0
"""
        rows = parse(raw)
        self.assertEqual(str(rows.index[0]), "2026-01-01 00:00:00+00:00")
        self.assertEqual(list(rows.columns), ["PRES", "ATMP", "DEWP", "u", "v"])
        self.assertAlmostEqual(rows.iloc[0].PRES, 1012)
        self.assertAlmostEqual(rows.iloc[0].ATMP, 10)
        self.assertAlmostEqual(rows.iloc[0].u, 0)
        self.assertAlmostEqual(rows.iloc[0].v, -8 * np.cos(np.deg2rad(10)))
        self.assertTrue(np.isnan(rows.iloc[1]).all())
        with self.assertRaises(ValueError):
            parse(b"wrong station file")

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_offshore_response_reserves_one_hour_and_requires_both_regions(self) -> None:
        from pipeline.plains import buoys, ocean

        width = buoys.SITES * buoys.CHANNELS
        model = ocean.Marine(
            np.zeros((width, 3)),
            np.ones(width),
            np.zeros((4, 2)),
            np.full((ocean.WIDTH, 4, 4), 0.1),
            {"gain": 0.75},
        )
        reports = np.full((buoys.SPAN + 3, buoys.SITES, buoys.CHANNELS), 1.0)

        def signal() -> tuple[np.ndarray, np.ndarray]:
            return model.design(reports, HOUR - buoys.SPAN, np.array([HOUR]))

        x, ok = signal()
        self.assertTrue(ok[0])
        reports[buoys.SPAN :] = np.nan
        np.testing.assert_array_equal(x, signal()[0])
        shifts = model.predict(x, np.arange(49))
        self.assertEqual(shifts.shape, (1, 49, 4))
        self.assertTrue((shifts[:, :25] == 0).all())
        self.assertTrue((shifts[:, 25:] > 0).all())
        self.assertLessEqual(abs(shifts).max(), 1.25)
        reports[:, :6] = np.nan
        empty, ok = signal()
        self.assertFalse(ok[0])
        self.assertFalse(model.predict(empty, np.arange(49)).any())
        reports[:] = np.nan
        empty, ok = signal()
        self.assertTrue(np.isfinite(empty).all())


class RuralObservationTests(unittest.TestCase):
    def test_rural_decoder_requires_observed_instantaneous_air_readings(self) -> None:
        from pipeline.plains import hads

        a, b, c, d = list(hads.INDEX)[:4]
        raw = f"""station,utc_valid,TAIRGZZ,XRIRGZZ,TAIFGZZ,TAHRMZZ,TAIRGZ
{a},2025-12-31 17:00:00,37,80,75,75,
{a},2025-12-31 17:45:00,34,100,70,70,
{a},2025-12-31 17:45:01,76,80,72,72,
{a},2025-12-31 18:05:00,64,90,73,73,
{b},2025-12-31 16:44:59,34,100,80,80,
{b},2025-12-31 17:30:00,,90,40,40,
{c},2025-12-31 17:30:00,,50,50,50,68
{d},2025-12-31 17:30:00,44,90,44,45,43
"""
        obs = hads.decode(raw.encode(), HOUR, HOUR + 1)[0]
        np.testing.assert_allclose(obs[0], [34, 34, 15], atol=0.001)
        self.assertTrue(np.isnan(obs[1]).all())
        self.assertAlmostEqual(obs[2, 1], 48.67, delta=0.12)
        self.assertTrue(np.isnan(obs[3]).all())
        self.assertEqual(np.isfinite(obs[:, 0]).sum(), 2)
        with self.assertRaises(ValueError):
            hads.decode(b"station,utc_valid,TAIFGZZ,TAIRMZZ\n", HOUR, HOUR + 1)

    def test_hads_telemetry_is_optional(self) -> None:
        from pipeline.plains import hads

        with (
            patch.object(hads, "fetch", side_effect=ValueError("No readings")),
            self.assertLogs(hads.LOG, level="WARNING"),
        ):
            self.assertTrue(np.isnan(hads.current(HOUR)).all())

    def test_delayed_sensors_compare_earlier_reports_only(self) -> None:
        from pipeline.plains.road_adjustment import (
            AIRPORTS,
            RURAL,
            Background,
            anomalies,
            background,
        )

        n = len(AIRPORTS)
        current = np.full((1, n, 2), 50, np.float32)
        prior = current - 6
        data = np.full((1, len(RURAL), 3), 50, np.float32)
        data[..., 2] = 37
        mapper = Background(AIRPORTS, RURAL)
        reference = background(mapper, current, data, prior)
        expected = mapper.estimate(current) - 3
        np.testing.assert_allclose(reference, expected, atol=0.001)
        self.assertTrue(np.isnan(anomalies(data, reference)).all())
        self.assertTrue(np.isfinite(anomalies(data, reference, True)).all())
        data[0, :2, 2] = [14, 76]
        self.assertTrue(np.isnan(anomalies(data, reference, True)[0, :2]).all())


class DopplerObservationTests(unittest.TestCase):
    def test_folded_radar_winds_need_no_reference_velocity(self) -> None:
        from pipeline.plains.doppler_data import summarize
        from pipeline.plains.doppler_fit import KNOTS, fit

        az = np.arange(360) + 0.5
        gates = np.arange(2500, 48000, 250)
        rng = np.random.default_rng(32941)
        u, v = 24, -18
        radial = np.sin(np.deg2rad(az)) * u + np.cos(np.deg2rad(az)) * v
        rings = []
        # Velocities wrap more than once at a 9 m/s Nyquist.
        for elev in (0.5, 1.5, 2.5, 3.5, 4.5, 6):
            actual = np.cos(np.deg2rad(elev)) * radial[:, None]
            noisy = actual + rng.standard_normal((len(az), len(gates)))
            rings.append(summarize((noisy + 9) % 18 - 9, az, gates, elev, 9))
        volume = np.concatenate(rings)
        p = fit(volume)
        np.testing.assert_allclose(p[:, 0], u * KNOTS, atol=0.2)
        np.testing.assert_allclose(p[:, 1], v * KNOTS, atol=0.2)
        # A narrow sector is insufficient even with thousands of gates.
        volume["obs"]["count"][:, 20:] = 0
        self.assertTrue(np.isnan(fit(volume)).all())

    def test_vertical_gaps_and_subterranean_layers(self) -> None:
        from pipeline.plains.doppler_fit import HEIGHTS, at_height

        p = np.full((len(HEIGHTS), 5), np.nan, np.float32)
        p[1:3] = [[5, 15, 1, 1, 0.8], [11, 21, 1, 1, 1]]
        p[11] = [25, 31, 1, 1, 1]
        out = at_height(p, np.array([-500, 500, 1600, 2360, 5000]))
        np.testing.assert_allclose(out[1], [8, 18, 0.9])
        np.testing.assert_allclose(out[3], [25, 31, 0.75])
        self.assertTrue(np.isnan(out[[0, 2, 4]]).all())

    def test_sampling_is_independent_of_archive_contents(self) -> None:
        from pipeline.plains.doppler_data import sample

        self.assertEqual(sample(2025), sample(2025))
        for year in (2025, 2026):
            dates = sample(year)
            self.assertEqual(len(dates), len(set(dates)))
            for _, cycle, lead in dates:
                self.assertEqual(cycle.year, year)
                self.assertEqual((cycle.hour + lead) % 12, 0)
                self.assertGreater(lead, 0)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_wind_selection_protects_each_lead_and_missing_levels(self) -> None:
        from pipeline.plains.doppler import Response
        from pipeline.plains.verify_doppler import Trials, calibrate, score

        n = 300
        leads = np.tile([1, 2, 3, 4, 6], n // 5)
        target = np.full((n, 3, 2), 12.0)
        change = np.full_like(target, -5)
        change[leads == 4, 1] = 2  # Only the shorter lead in the second bin improves.
        change[:, 2] = np.nan
        start = observations.hour(datetime(2025, 1, 1, tzinfo=UTC)) + np.arange(n) * 28
        trials = Trials(start, leads, np.zeros(n), target, target + 4, change, {}, n)
        gain = calibrate(trials)
        np.testing.assert_allclose(gain[:, 0], [0.7, 0.7, 0.7, 0.5, 0.5, 0.375, 0.25])
        np.testing.assert_allclose(gain[:, 1], [0.7, 0.7, 0.7, 0, 0, 0, 0])
        self.assertFalse(gain[:, 2].any())
        report = score(trials, gain)
        self.assertEqual(report["applied"]["n"], n + 120)
        self.assertEqual(report["pooled"]["n"], 3 * n)
        self.assertGreater(report["applied"]["savings95"][0], 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wind.npz"
            Response(gain, report).save(path)
            saved = Response.load(path)
            np.testing.assert_array_equal(saved.gain, gain)
            self.assertEqual(saved.info, report)
            gain[6, 1] = 0.1  # No reactivation after a failed bin.
            Response(gain, report).save(path)
            with self.assertRaises(ValueError):
                Response.load(path)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_wind_influence_is_local_and_quality_gated(self) -> None:
        from pipeline.plains import doppler
        from pipeline.plains.doppler_fit import HEIGHTS

        gains = np.tile([0.5, 0.5, 0.3], (7, 1))
        gains[3:, 0] = 0
        model = doppler.Response(gains, {})
        sensors = [{"site": "KAAA", "lon": -97, "lat": 40, "z": 300}]
        field = np.array([[[5, 0, 800], [80, 0, 1500], [2, 0, 3050]]])
        profile = np.tile([20, 0, 1, 1, 1], (1, len(HEIGHTS), 1))
        points = np.array([[-97, 40], [-97, 40.6], [-97, 41.1]])
        stamp = observations.instant(HOUR)
        with (
            patch.object(doppler, "observe", return_value=(sensors, profile)),
            patch.object(doppler, "interpolate", return_value=field),
        ):
            delta, log = model.current(stamp, np.empty(0), points)
        self.assertEqual(
            log[0]["levels"],
            [
                {"mb": 925, "kt": 20.0, "from": 270, "through": 2},
                {"mb": 700, "kt": 20.0, "from": 270, "through": 6},
            ],
        )
        np.testing.assert_allclose(delta[0, :, 0], [15, 0, 16])
        self.assertGreater(delta[0, 0, 0], delta[1, 0, 0])
        self.assertGreater(delta[1, 0, 0], 0.0)
        np.testing.assert_array_equal(delta[2], 0.0)
        with patch.object(doppler, "observe", return_value=([], np.empty(0))):
            self.assertEqual(model.current(stamp, np.empty(0), points), (None, []))


class LayerCalibrationTests(unittest.TestCase):
    def test_soundings_repeat_map_corrections_in_order_and_require_both_files(self) -> None:
        from scipy.sparse import csr_matrix

        from pipeline.plains import profiles
        from pipeline.plains.layer_calibration import TARGETS, WIDTH, LayerCalibration

        ground = np.array([[62, 57, -5, 6, 10, 15, 10]], np.float32)
        aloft = np.zeros((49, 13, 8, 5), np.float32)
        aloft[..., 4] = np.array([820, 1480, 3120, 5480, 7050, 9380, 10380, 12200])
        aloft[..., 0] = np.array([12, 11, -2, -17, -29, -35, -51, -55])
        aloft[..., 1] = aloft[..., 0] - 4
        aloft[..., 2] = 15
        matrix = csr_matrix(np.full((1, 13), 1 / 13, np.float32))
        weights = np.zeros((8, WIDTH, TARGETS), np.float32)
        weights[:, 0] = [0.55, 0.5, 2, 1, 2, 1, 4]
        weights[:, 2] = [0.15, 0.25, 0.25, -1, 0, 1, 1]
        correction = LayerCalibration(weights, np.ones((8, 3), np.float32), {})
        shifts = np.array([[[5.0, 2.0], [-4.0, 2.0], [1.0, -1.0]]], np.float32)
        gains = np.tile([0.4, 0.5, 0.15], (7, 1)).astype(np.float32)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(grids, "mask", return_value=np.ones((1, 1), bool)),
        ):
            w = grids.Writer(Path(tmp) / STAMP)
            folder = w.folder
            columns = profiles.Columns(
                folder, Mock(), matrix, np.array([550.0], np.float32), aloft, correction
            )
            np.save(folder / "velocity.npy", shifts)
            with self.assertRaises(ValueError):
                w.finish()
            np.save(folder / "velocity_gain.npy", gains)
            expected = []
            for h in range(49):
                upper = (matrix @ aloft[h].reshape(13, -1)).reshape(1, 8, 5)
                columns.prepare(HOUR + h, ground, upper)
                if h < len(gains):
                    upper[:, :3, 2:4] += shifts * gains[h, :, None]
                expected.append(upper[0].copy())
            columns.finish()
            w.finish()
            r = grids.Reader(Path(tmp), STAMP)
            with patch.object(profiles, "_model") as fetch:
                fetch.return_value.profile.side_effect = lambda g, u, v: u
                for start, stop in [(0, 49), (4, 5), (6, 9), (48, 49)]:
                    _, actual = profiles.column_range(r, 0, start, stop)
                    np.testing.assert_allclose(actual, expected[start:stop], atol=1e-4)
                (folder / "layers.npz").unlink()
                with self.assertRaises(ValueError):
                    profiles.column_range(r, 0, 0, 1)

    def test_one_column_and_full_array_are_consistent_and_bounded(self) -> None:
        from pipeline.plains.layer_calibration import TARGETS, WIDTH, LayerCalibration

        ground = np.tile(np.array([965, 19, 8, 7, 9, 385], np.float32), (25, 1))
        original = np.zeros((25, 8, 5), np.float32)
        original[..., 4] = [800, 1500, 3000, 5600, 7250, 9400, 10400, 12200]
        original[..., 0] = [15, 12, -2, -17, -31, -45, -53, -52]
        original[..., 1] = original[..., 0] - 1
        original[..., 2:4] = [7, 11]
        untouched = original.copy()
        leads = np.arange(25)
        times = leads + 24 * 19873
        weights = np.zeros((8, WIDTH, TARGETS), np.float32)
        weights[:, 0] = [0.8, -50, -100, -80, -60, 8, 1000]
        gains = np.ones((8, 3), np.float32)
        gains[2:] = 0
        calibrator = LayerCalibration(weights, gains, {"note": "unit test"})
        corrected = calibrator.apply(ground, original, times, leads)
        np.testing.assert_array_equal(untouched, original)
        np.testing.assert_array_equal(corrected[:, 2:], original[:, 2:])
        self.assertTrue(np.all(corrected[..., 0] >= corrected[..., 1]))
        self.assertLess(abs(corrected[..., 4] - original[..., 4]).max(), 17)
        self.assertLess(corrected[12, 0, 0], corrected[6, 0, 0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layers.npz"
            calibrator.save(path)
            reader = LayerCalibration.load(path)
            for i in range(25):
                j = slice(i, i + 1)
                np.testing.assert_allclose(
                    reader.apply(ground[j], original[j], times[j], leads[j]), corrected[j]
                )
            gains[0, 0] = 1.1
            calibrator.save(path)
            with self.assertRaises(ValueError):
                LayerCalibration.load(path)

    @unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
    def test_joint_criteria_reject_improvements_at_expense_of_direction(self) -> None:
        from pipeline.plains.train_layers import select

        base = np.ones((48, 6), np.float32)
        group = np.arange(len(base)) % 4
        proposal = base * 0.82
        proposal[:, 4] = 1.07
        proposal[group < 2, 5] = 1.01
        gain, _ = select(base, proposal, group)
        np.testing.assert_equal(gain, [1, 0, 0])


class ParcelTests(unittest.TestCase):
    def test_observed_buoyancy_to_ceiling_and_separate_mixed_parcel(self) -> None:
        """Davenport 2025-08-10 00Z. IGRA measurements sampled onto our pressure levels."""
        from pipeline.plains.columns import PRESSURES
        from pipeline.plains.parcels import extended
        from pipeline.plains.thermo import lift

        ground = np.array([[986.79, 29.30, 24.8, 0, 0, 230]], np.float32)
        levels = np.full((1, len(PRESSURES), 5), np.nan, np.float32)
        levels[0, :, 0] = [
            np.nan,
            27.914,
            25.703,
            24.900,
            24.732,
            22.405,
            21.500,
            20.568,
            18.332,
            16.620,
            14.896,
            12.342,
            9.700,
            4.816,
            0.404,
            -2.627,
            -7.600,
            -12.770,
            -18.200,
            -25.334,
            -34.100,
            -44.200,
            -56.100,
        ]
        levels[0, :, 1] = [
            np.nan,
            23.438,
            22.516,
            19.200,
            14.891,
            15.566,
            14.700,
            10.989,
            9.202,
            7.440,
            5.953,
            4.855,
            3.800,
            0.912,
            -2.098,
            -5.953,
            -11.400,
            -15.390,
            -21.200,
            -28.285,
            -36.500,
            -47.700,
            -59.200,
        ]
        # Reference uses MetPy parcel trajectories integrated on a 1 mb mesh,
        # allowing a parcel that stays buoyant at 200 mb.
        result = extended(ground, levels)
        surface = lift(ground[:, 0], ground[:, 1] + 273.15, ground[:, 2] + 273.15, levels, trace=True)
        self.assertGreater(surface["parcel"][0, -1], levels[0, -1, 0])
        self.assertAlmostEqual(float(surface["cape"][0]), 4318, delta=21)
        self.assertAlmostEqual(float(result["mucape"][0]), 4318, delta=21)
        self.assertAlmostEqual(float(result["mlcape"][0]), 2327, delta=21)
        self.assertAlmostEqual(float(result["mlcin"][0]), -97.5, delta=5)
        self.assertAlmostEqual(float(result["dcape"][0]), 846.2, delta=3)

    def test_no_surface_energy_below_elevated_buoyancy(self) -> None:
        from pipeline.plains.columns import PRESSURES
        from pipeline.plains.parcels import extended, starters
        from pipeline.plains.thermo import lift

        ground = np.array([[935.0, 12.0, 9.0, 0, 0, 700]], np.float32)
        levels = np.zeros((1, len(PRESSURES), 5), np.float32)
        z = 8000 * np.log(935 / PRESSURES)
        levels[0, :, 0] = 24 - 0.009 * z
        levels[0, :, 1] = levels[0, :, 0] - 5
        levels[0, :, 4] = z + 700
        levels[0, z <= 0] = np.nan
        output = lift(
            ground[:, 0], ground[:, 1] + 273.15, ground[:, 2] + 273.15, levels, ground_z=ground[:, 5]
        )
        self.assertEqual(float(output["cape_03km"][0]), 0.0)
        mixed, unstable, descending = starters(ground, levels)
        self.assertGreater(float(mixed[0, 1]), ground[0, 1] + 273.15)
        self.assertTrue(635 <= unstable[0, 0] < 935)
        self.assertTrue(500 <= descending[0, 0] <= 700)
        expected = extended(ground, levels)
        levels[0, z <= 0] = 42.0
        for k, v in extended(ground, levels).items():
            np.testing.assert_allclose(v, expected[k])
