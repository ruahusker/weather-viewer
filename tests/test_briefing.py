"""Regression checks for the scheduled Nebraska weather desk, without billable calls."""

import io
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from pipeline.briefing import editor, guidance
from pipeline.briefing.publish import atomic_json, publish
from web import meteogram


class BriefingTests(unittest.TestCase):
    def test_slots_are_local_across_clock_changes(self) -> None:
        for date, offset in [("2027-03-13", -5), ("2027-11-06", -6)]:
            t = datetime.fromisoformat(date + "T21:00").replace(tzinfo=guidance.CT)
            for hour in (6, 9, 12, 15, 18, 21):
                t = guidance.next_slot(t)
                self.assertEqual(t.hour, hour)
                self.assertEqual(t.utcoffset().total_seconds(), offset * 3600)
                self.assertEqual(t.minute, 0)

    def test_missing_or_reset_accumulations_do_not_become_dry_forecasts(self) -> None:
        self.assertEqual(guidance.increment({6: 1.2, 30: 1.5}, 6, 30), 0.3)
        self.assertEqual(guidance.increment({6: 0, 30: 0}, 6, 30), 0)
        for series in [{6: 0}, {30: 0}, {6: 1, 30: 0}, {6: 1, 30: None}]:
            self.assertIsNone(guidance.increment(series, 6, 30))

    def test_schema_rejects_missing_days_and_bad_frames(self) -> None:
        rules = editor.SCHEMA["properties"]
        for value, rule in [
            (["wind"] * 6, editor.CITY["properties"]["days"]),
            (17, rules["frame"]),
            ("other", rules["layer"]),
            (float("nan"), editor.CITY["properties"]["snow"]),
        ]:
            with self.assertRaises(ValueError):
                editor.validate(value, rule)

    def test_failed_publication_does_not_replace_current_edition(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            public = work / "public"
            public.mkdir()
            manifest = public / "latest.json"
            atomic_json(manifest, {"edition": "previous"})
            with (
                patch.object(
                    guidance, "collect", return_value={"sites": {"OMA": {"models": {}}}}
                ),
                patch("pipeline.briefing.maps.render", return_value={"frames": []}),
                patch.object(
                    editor, "compose", side_effect=ValueError("invalid response")
                ),
                self.assertRaisesRegex(ValueError, "invalid response"),
            ):
                publish(work, public, datetime.now(guidance.CT))
            self.assertEqual(guidance.read(manifest), {"edition": "previous"})
            self.assertEqual(list(public.iterdir()), [manifest])

    def test_alert_filtering(self) -> None:
        now = datetime.fromisoformat("2026-12-22T08:00:00-06:00")

        def entry(status: str, end: str) -> dict:
            return {
                "properties": {
                    "status": status,
                    "ends": end,
                    "event": "Winter Weather Advisory",
                    "onset": "2026-12-22T18:00:00-06:00",
                    "severity": "Moderate",
                }
            }

        later = "2026-12-24T00:00:00-06:00"
        with patch.object(
            guidance,
            "get",
            return_value={
                "features": [
                    entry("Actual", later),
                    entry("Actual", now.isoformat()),
                    entry("Test", later),
                ]
            },
        ):
            filtered = guidance.alerts(now)
        for rows in filtered.values():
            self.assertEqual([a["end"] for a in rows], [later])

    def test_nws_retries_then_keeps_other_city_available(self) -> None:
        now = datetime.now(guidance.CT)
        forbidden = HTTPError("https://api.weather.gov", 403, "Forbidden", {}, None)
        with (
            patch("pipeline.briefing.guidance.time.sleep") as sleep,
            patch("pipeline.briefing.guidance.urllib.request.urlopen", side_effect=[
                forbidden, forbidden, forbidden, io.BytesIO(b'{"features":[]}'),
            ]) as fetch,
            self.assertLogs(guidance.LOG, level="WARNING"),
        ):
            self.assertEqual(guidance.alerts(now), {"OMA": None, "LNK": []})
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [15, 60])
        self.assertEqual(fetch.call_count, 4)
        self.assertIn("40.81,-96.68", fetch.call_args.args[0].full_url)

    def test_invalid_nws_response_does_not_imply_clear_conditions(self) -> None:
        with (
            patch.object(guidance, "get", side_effect=[{"features": {}}, {"features": [None]}]),
            self.assertLogs(guidance.LOG, level="WARNING"),
        ):
            self.assertEqual(guidance.alerts(datetime.now(guidance.CT)), {"OMA": None, "LNK": None})

    def test_missing_city_alerts_still_publish_with_explicit_unknown(self) -> None:
        now = datetime.now(guidance.CT)
        packet = {
            "issue": now.isoformat(),
            "nextIssue": guidance.next_slot(now).isoformat(),
            "sites": {"OMA": {"models": {}}},
            "alerts": {"OMA": None, "LNK": [{"event": "Advisory", "description": "private"}]},
            "regional": {},
            "tracks": {},
        }

        def narrate(command: list[str], **kwargs: object) -> None:
            Path(command[-1]).write_bytes(bytes(10001))

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(guidance, "collect", return_value=packet),
            patch("pipeline.briefing.maps.render", return_value={"frames": []}),
            patch.object(editor, "compose", return_value={"audio": "Briefing"}),
            patch("pipeline.briefing.publish.subprocess.run", side_effect=narrate),
        ):
            work = Path(temp)
            public = work / "public"
            publish(work, public, now)
            edition = guidance.read(public / "latest.json")["edition"]
            result = guidance.read(public / edition / "forecast.json")
            self.assertEqual(result["alerts"], {"OMA": None, "LNK": [{"event": "Advisory"}]})

    def test_plains_included_in_models_and_enforces_freshness(self) -> None:
        self.assertIn("plains", guidance.MODELS)
        start = datetime(2026, 12, 26, 21, 0, tzinfo=UTC)
        times = [start + timedelta(hours=h) for h in range(0, 49, 3)]
        now = datetime(2026, 12, 26, 22, 0, tzinfo=UTC)
        hours = [round((t - datetime(2026, 12, 26, 19, 0, tzinfo=UTC)).total_seconds() / 3600) for t in times]
        payload = {
            "label": "FART",
            "run_id": "2026122619",
            "series": {
                "temp_2m": [[h, 30.0 + i * 0.5] for i, h in enumerate(hours)],
                "wind_gusts": [[h, 12.0] for h in hours],
                "snow_total": [[0, 0.0], *[[h, round(i * 0.1, 2)] for i, h in enumerate(hours)]],
                "rain_total": [[0, 0.0], *[[h, round(i * 0.02, 2)] for i, h in enumerate(hours)]],
            },
        }
        with patch.object(guidance, "get", return_value=payload):
            entry = guidance.point("OMA", "plains", now, times)
        self.assertEqual(entry["name"], "FART")
        self.assertEqual(entry["run"], "2026122619")
        self.assertEqual(len(entry["temps"]), 17)
        self.assertEqual(len(entry["gusts"]), 17)
        self.assertEqual(entry["snow"], [0.8, 1.6])
        self.assertEqual(entry["rain"], [0.16, 0.32])
        stale_now = datetime(2026, 12, 27, 5, 0, tzinfo=UTC)
        with patch.object(guidance, "get", return_value=payload):
            with self.assertRaisesRegex(ValueError, "stale model"):
                guidance.point("OMA", "plains", stale_now, times)

    def test_recent_changes_extracts_spaced_plains_trends_and_ignores_errors(self) -> None:
        start = datetime(2026, 12, 26, 21, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plains_dir = root / "data/plains/grids"
            for run in ("2026122619", "2026122618", "2026122617", "2026122615", "2026122614"):
                (plains_dir / run).mkdir(parents=True)
            totals = {
                "2026122619": 0.40,
                "2026122618": 0.35,
                "2026122617": 0.30,
                "2026122615": 0.20,
                "2026122614": 0.10,
            }

            class FakeReader:
                def __init__(self, folder: Path, run_id: str) -> None:
                    self.run_id = run_id

                def series(self, params: tuple, lat: float, lon: float) -> dict:
                    h = round((start - guidance.utc_run(self.run_id)).total_seconds() / 3600)
                    return {"precip_total": [[h, 0.05], [h + 24, 0.05 + totals[self.run_id]]]}

            with (
                patch.object(guidance, "ROOT", root),
                patch.object(guidance, "CUBES", root / "cubes"),
                patch("pipeline.plains.grids.Reader", FakeReader),
            ):
                trends = guidance.recent_changes("OMA", start)
            self.assertEqual(
                trends["plains"],
                [["2026122615", 0.2], ["2026122617", 0.3], ["2026122619", 0.4]],
            )

            class BrokenReader:
                def __init__(self, folder: Path, run_id: str) -> None:
                    raise OSError("unreadable")

            with (
                patch.object(guidance, "ROOT", root),
                patch.object(guidance, "CUBES", root / "cubes"),
                patch("pipeline.plains.grids.Reader", BrokenReader),
            ):
                self.assertEqual(guidance.recent_changes("OMA", start), {})

    def test_meteogram_sample_run_plains_derives_rain_and_snow_totals(self) -> None:
        raw = {
            "temp_2m": [[0, 31.0], [1, 30.0], [2, 29.0]],
            "precip_total": [[1, 0.10], [2, 0.25]],
            "kuchera_total": [[1, 0.80], [2, 0.70]],
            "snow_10to1_total": [[1, 0.50], [2, 1.50]],
        }

        class FakeReader:
            def __init__(self, folder: Path, run_id: str) -> None:
                pass

            def series(self, params: tuple, lat: float, lon: float) -> dict:
                return {k: list(raw[k]) for k in params if k in raw}

        with patch("pipeline.plains.grids.Reader", FakeReader):
            full = meteogram.sample_run("plains", "2026122619", 41.3, -95.89, None)
        self.assertEqual(full["label"], "FART")
        self.assertEqual(full["series"]["snow_total"], [[0, 0.0], [1, 0.8], [2, 0.8]])
        self.assertEqual(full["series"]["rain_total"], [[0, 0.0], [1, 0.05], [2, 0.1]])
        self.assertEqual(full["units"]["snow_total"], "in")
        self.assertEqual(full["units"]["rain_total"], "in")
        self.assertNotIn("kuchera_total", full["series"])
        self.assertNotIn("snow_10to1_total", full["series"])

        raw_missing = {"temp_2m": [[0, 31.0], [1, 30.0]], "precip_total": [[1, 0.10]]}

        class SparseReader:
            def __init__(self, folder: Path, run_id: str) -> None:
                pass

            def series(self, params: tuple, lat: float, lon: float) -> dict:
                return {k: list(raw_missing[k]) for k in params if k in raw_missing}

        with patch("pipeline.plains.grids.Reader", SparseReader):
            sparse = meteogram.sample_run("plains", "2026122619", 41.3, -95.89, None)
        self.assertNotIn("snow_total", sparse["series"])
        self.assertNotIn("rain_total", sparse["series"])
