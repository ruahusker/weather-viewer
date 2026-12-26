"""Monitor behavior across forecast cycles, partial fits and service interruptions."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from pipeline.plains import service
from pipeline.plains.service import publication_window, record
from web.plains_monitor import dashboard_html, pending_cycle, snapshot, training


class MonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.maps = self.root / "rendered"
        self.run = "2026122314"
        self.start = int(datetime(2026, 12, 23, 14, tzinfo=UTC).timestamp())

    def state(self, minute: int = 20, **job: object) -> dict:
        now = self.start + minute * 60
        payload = {"stamp": self.run, "updated": now, "slot": 16, **job}
        (self.root / "publisher.json").write_text(json.dumps(payload))
        return snapshot(self.root, self.maps, now)

    def publish(self, hour: int, complete: bool = True) -> None:
        path = self.maps / f"20261223{hour:02d}"
        path.mkdir(exist_ok=True, parents=True)
        (path / "run_meta.json").write_text(
            json.dumps(
                {
                    "run_id": path.name,
                    "is_complete": complete,
                    "completed_fxx": list(range(49)),
                    "published_at": f"2026-12-23T{hour:02d}:22:01Z",
                    "parameters": ["one", "two"],
                    "plains": {
                        "preview": True,
                        "learning": {"issues": 7, "adopted": 0},
                        "observations": {"surface": 651, "radars": 27, "balloons": 48},
                    },
                }
            )
        )

    def test_visible_and_pending_runs_are_separate(self) -> None:
        self.publish(13)
        self.publish(14, False)
        for minute in (2, 10):
            d = self.state(minute, stamp="2026122313", state="complete")
            self.assertEqual(d["phase"], "waiting")
            self.assertEqual(d["next_start"], self.start + 16 * 60)
        record(self.root / "progress.json", stamp=self.run, phase="render", frames=32)
        info = json.loads((self.root / "progress.json").read_text())
        info["updated"] = self.start + 1140
        (self.root / "progress.json").write_text(json.dumps(info))
        d = self.state(state="running", started=self.start + 960)
        self.assertEqual(
            (d["latest"]["run"], d["phase"], d["frames"]), ("2026122313", "render", 32)
        )
        self.assertEqual(d["elapsed"], 240)
        self.assertIsNone(d["next_start"])
        self.publish(14)
        d = self.state(
            24, state="complete", started=self.start + 960, finished=self.start + 1322
        )
        self.assertEqual(
            (d["latest"]["run"], d["latest"]["layers"], d["runtime"]),
            (self.run, 2, 362),
        )
        self.assertEqual(d["next_start"], self.start + 76 * 60)

    def test_pending_button_yields_to_frames_and_expires(self) -> None:
        previous = "2026122313"
        job = dict(state="running", started=self.start + 960, budget=3420, horizon=84)
        self.state(**job)
        now = self.start + 1200
        self.assertEqual(pending_cycle(self.root, previous, now), (self.run, 84))
        self.assertIsNone(pending_cycle(self.root, self.run, now))
        self.assertIsNone(pending_cycle(self.root, previous, now + 91))
        self.state(minute=74, **job)
        self.assertIsNone(pending_cycle(self.root, previous, self.start + 74 * 60))
        self.state(**dict(job, state="failed"))
        self.assertIsNone(pending_cycle(self.root, previous, now))

    def test_monitor_link_follows_public_hours_only(self) -> None:
        self.publish(13)
        (self.maps / self.run).mkdir()
        job = dict(state="running", started=self.start + 960, horizon=84)
        progress = {"stamp": self.run, "updated": self.start + 1100, "phase": "render", "frames": 6}
        (self.root / "progress.json").write_text(json.dumps(progress))
        self.assertIsNone(self.state(**job)["available_through"])
        for hours, expected in (([0], 0), ([0, 1, 2], 2), ([0, 2], None)):
            meta = dict(run_id=self.run, updating=True, is_complete=False, completed_fxx=hours)
            (self.maps / self.run / "run_meta.json").write_text(json.dumps(meta))
            status = self.state(**job)
            self.assertEqual(status["available_through"], expected)
            self.assertEqual(status["latest"]["run"], "2026122313")

    def test_render_crossing_the_hour_retains_its_issue_and_progress(self) -> None:
        record(self.root / "progress.json", stamp=self.run, phase="render", frames=78)
        job = {"started": self.start + 975, "state": "running", "horizon": 84}
        d = self.state(65, **job)
        self.assertEqual((d["run"], d["frames"], d["expected"]), (self.run, 78, 85))
        self.assertEqual((d["phase"], d["elapsed"], d["next_start"]), ("render", 2925, None))
        for minute in (74, 75):
            d = self.state(minute, **job)
            self.assertEqual((d["run"], d["phase"]), ("2026122315", "waiting"))
            self.assertEqual(d["next_start"], self.start + 76 * 60)
        self.publish(14)
        self.assertEqual(self.state(66, **job)["phase"], "waiting")

    def test_echo_method_follows_the_first_visible_forecast(self) -> None:
        self.publish(13)
        self.publish(14, False)
        for hour in ("13", "14"):
            directory = self.maps / ("20261223" + hour)
            (directory / "reflectivity").mkdir()
            path = directory / "run_meta.json"
            meta = json.loads(path.read_bytes())
            meta["parameters"].append("reflectivity")
            info = dict(first=1, last=12, fields=["reflectivity"])
            meta["plains"]["echo_evolution"] = info
            if hour == "14":
                info["detail"] = "bounded-advection-v2"
                meta.update(updating=True, completed_fxx=[0], available={"reflectivity": [0]})
            else:
                (directory / "reflectivity/f01.webp").write_bytes(b"complete")
            path.write_text(json.dumps(meta))
        job = dict(state="running", started=self.start + 960, horizon=84)
        record(self.root / "progress.json", stamp=self.run, phase="render", frames=3)
        state = self.state(**job)
        self.assertEqual(state["latest"]["echo"], {"run": "2026122313", "tracking": False})
        self.assertIsNone(state["updating_echo"])
        meta["completed_fxx"].append(1)
        path.write_text(json.dumps(meta))
        self.assertIsNone(self.state(**job)["updating_echo"])
        meta["available"]["reflectivity"].append(1)
        path.write_text(json.dumps(meta))
        self.assertIsNone(self.state(**job)["updating_echo"])
        (directory / "reflectivity/f01.webp").write_bytes(b"ready")
        tracked = {"run": self.run, "tracking": True}
        self.assertEqual(self.state(**job)["updating_echo"], tracked)
        self.assertIsNone(self.state(state="failed")["updating_echo"])
        meta.update(is_complete=True, updating=False)
        del meta["available"]
        path.write_text(json.dumps(meta))
        self.assertEqual(self.state(state="complete")["latest"]["echo"], tracked)
        meta["plains"]["echo_domain"] = {"domain": "continental"}
        path.write_text(json.dumps(meta))
        self.assertEqual(self.state(state="complete")["latest"]["echo"],
                         {**tracked, "continental": True})
        meta["plains"]["echo_evolution"] = "invalid"
        path.write_text(json.dumps(meta))
        self.assertIsNone(self.state(state="complete")["latest"]["echo"])

    def test_cutoffs_and_late_retries(self) -> None:
        at = datetime.fromtimestamp(self.start, UTC)
        start = at + timedelta(minutes=16)
        end = at + timedelta(minutes=73, seconds=59)
        self.assertTrue(publication_window(at, start, end, national=True))
        self.assertFalse(publication_window(at, start, end, national=False))
        self.assertFalse(publication_window(at, end, end, national=True))
        self.assertFalse(publication_window(at, start, end + timedelta(seconds=1), national=True))
        self.assertFalse(publication_window(at, start, at, national=True))
        with patch.object(service, "NATIONAL", True):
            self.assertEqual(service.budget(start), 3460)
            for minute in (16, 29, 43, 51):
                attempt = at.replace(minute=minute, second=59)
                finish = attempt + timedelta(seconds=service.budget(attempt))
                self.assertEqual(finish, at + timedelta(minutes=73, seconds=40))
                self.assertLess(finish, end)
                self.assertTrue(publication_window(at, attempt, finish, national=True))
        with patch.object(service, "NATIONAL", False):
            self.assertEqual(service.budget(start), 600)

    def test_inactive_sensors_are_distinct_from_an_empty_scan(self) -> None:
        self.publish(14)
        latest = self.state(state="complete")["latest"]
        self.assertIsNone(latest["doppler"])
        self.assertIsNone(latest["lightning"])
        path = self.maps / self.run / "run_meta.json"
        record = json.loads(path.read_text())
        model = record["plains"]
        model["components"] = ["flash", "glm"]
        model["observations"].update(doppler_sites=0, volume_sites=18, glm_end=None)
        path.write_text(json.dumps(record))
        latest = self.state(state="complete")["latest"]
        self.assertEqual(latest["doppler"], 0)
        self.assertEqual(latest["volumes"], 18)
        self.assertIs(latest["lightning"], False)
        model["observations"].update(
            doppler_sites=15, doppler_levels=39, glm_end="2026-12-23T13:59Z"
        )
        path.write_text(json.dumps(record))
        latest = self.state(state="complete")["latest"]
        self.assertEqual((latest["doppler"], latest["wind_levels"]), (15, 39))
        self.assertIs(latest["lightning"], True)

    def test_state_verification_does_not_hide_the_newest_run(self) -> None:
        self.publish(13)
        self.publish(14)
        path = self.maps / self.run / "run_meta.json"
        obj = json.loads(path.read_text())
        obj["plains"]["learning"]["regions"] = {"all": "x" * 350_000}
        path.write_text(json.dumps(obj))
        info = self.state(state="complete")
        self.assertEqual(info["latest"]["run"], self.run)
        self.assertNotIn("regions", json.dumps(info))
        obj["plains"]["learning"]["regions"] = {"all": "x" * 2_097_152}
        path.write_text(json.dumps(obj))
        self.assertEqual(self.state(state="complete")["latest"]["run"], "2026122313")

    def test_failed_attempt_does_not_reuse_its_frames(self) -> None:
        self.publish(10)
        d = self.state(state="timeout")
        self.assertTrue(d["stale"])
        self.assertEqual(d["phase"], "timeout")
        self.assertEqual(d["next_start"], self.start + 29 * 60)
        (self.root / "progress.json").write_text(
            json.dumps(
                {
                    "stamp": self.run,
                    "phase": "render",
                    "frames": 18,
                    "updated": self.start + 1100,
                }
            )
        )
        d = self.state(30, state="running", slot=29, started=self.start + 1741)
        self.assertEqual((d["attempt"], d["phase"], d["frames"]), (2, "loading", 0))
        d = self.state(38, state="failed", slot=29)
        self.assertEqual(d["next_start"], self.start + 43 * 60)
        d = self.state(54, state="timeout", slot=43)
        self.assertEqual(d["next_start"], self.start + 76 * 60)
        self.assertEqual(self.state(55, stamp="")["phase"], "missed")

    def test_disconnected_or_bad_state_fails_locally(self) -> None:
        self.publish(13)
        d = self.state(state="running", updated=self.start)
        self.assertEqual(d["phase"], "offline")
        self.assertIsNone(d["next_start"])
        (self.root / "publisher.json").write_text("{")
        d = snapshot(self.root, self.maps, self.start)
        self.assertEqual(d["phase"], "offline")
        self.assertEqual(d["latest"]["frames"], 49)

    def test_report_only_confirmed_steps_and_no_log_lines(self) -> None:
        self.assertIsNone(training(self.root, self.start))
        for key in ("full", "adv", "third"):
            path = self.root / f"{key}.log"
            path.write_text(
                "2026-12-23 06:15:11,020 step 440/660 lr 0.1 private\ninvalid"
            )
            os.utime(path, (self.start, self.start))
        d = training(self.root, self.start + 15)
        self.assertEqual((d["step"], d["total"], d["stage"]), (1320, 1980, "training"))
        self.assertNotIn("private", json.dumps(d))
        self.assertEqual(training(self.root, self.start + 2600)["stage"], "quiet")
        for key in ("full", "adv", "third"):
            folder = self.root / "training" / key
            folder.mkdir(parents=True)
            (folder / "scores.jsonl").write_text(
                '{"step": 660, "steps": 660}\n{"partial":'
            )
        self.assertEqual(training(self.root, self.start)["stage"], "trained")

    def test_remote_training_progress_uses_source_timestamps(self) -> None:
        mirror = self.root / "training/mac"
        (mirror / "logs").mkdir(parents=True)
        path = mirror / "logs/third.log"
        path.write_text("2026-12-23 08:15:11,020 step 88/100 lr 0.1 private\n")
        os.utime(path, (self.start, self.start))
        local = self.root / "third.log"
        local.write_text("2026-12-23 08:01:12,112 step 32/100 lr 0.1 private\n")
        result = training(self.root, self.start + 2100)
        self.assertEqual(
            (result["host"], result["step"], result["stage"]), ("Mac", 88, "quiet")
        )
        self.assertNotIn("private", json.dumps(result))
        folder = mirror / "data/plains/training/third"
        folder.mkdir(parents=True)
        (folder / "scores.jsonl").write_text('{"step": 100, "steps": 100}\n')
        job = training(self.root, self.start)
        self.assertEqual(job["members"][0]["status"], "complete")
        self.assertIsNone(job["total"])

    def test_gpu_and_queued_air_fit_use_saved_steps(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        (path / "us-third.log").write_text(
            "2026-12-23 00:02:04,123 Neural network training device mps\n"
            "2026-12-23 00:03:04,123 step 140/300 lr 0.1 private\n"
        )
        (path / "us-air-b.log").write_text(
            "2026-12-23 00:02:04,120 Air 156/220, loss 0.5\n"
            "2026-12-23 00:02:04,123 Waiting for Metal GPU from saved step 120\n"
        )
        job = training(self.root, self.start)
        self.assertEqual(job["host"], "Mac")
        self.assertEqual(job["step"], 260)
        self.assertEqual([m["status"] for m in job["members"]], ["training", "queued"])
        self.assertEqual(job["members"][0]["device"], "GPU")
        self.assertNotIn("private", json.dumps(job))

    def test_national_mirror_keeps_last_step_without_claiming_gpu_activity(
        self,
    ) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        log = path / "us-air-c.log"
        log.write_text("2026-12-23 13:10:37,527 Air 27100/30000, loss 0.32\n")
        os.utime(log, (self.start, self.start))
        self.assertEqual(training(self.root, self.start + 45)["stage"], "training")
        stale = training(self.root, self.start + 301)
        self.assertEqual(stale["stage"], "quiet")
        self.assertEqual(stale["members"][0]["status"], "quiet")
        self.assertEqual(stale["step"], 27100)
        os.utime(log, (self.start + 310, self.start + 310))
        self.assertEqual(training(self.root, self.start + 330)["stage"], "training")

    def test_specialist_progress_and_checks_are_separate_from_core_steps(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        stamp = "2026-12-23 14:00:00,100 "
        for key, line in {
            "full": "step 5/10 lr 0.3",
            "select-gusts": "Neural network training device mps\n"
            + stamp
            + "Gust distribution 80/100 loss private",
            "select-sensors": "echo 4/4 score private\n"
            + stamp
            + "radar 7/10 score private",
            "confirm-scans": "3/7 2026-11-03 12:00:00+00:00 incomplete",
            "test-gusts": "F1-60 75833 pairs, skills private",
            "rain-validate": "Independent validation passed False, gains private",
            "package": "Packaged /private/models/fart-conus-v2",
        }.items():
            file = path / f"us-{key}.log"
            file.write_text(stamp + line + "\n")
            os.utime(file, (self.start, self.start))
        job = training(self.root, self.start + 5)
        self.assertEqual((job["step"], job["candidate"]), (5, "fart-conus-v2"))
        jobs = {r["name"]: r for r in job["specialists"]}
        self.assertEqual(
            (jobs["Wind gusts"]["step"], jobs["Wind gusts"]["device"]), (80, "GPU")
        )
        self.assertEqual(
            (jobs["Echo odds"]["status"], jobs["Radar"]["status"]),
            ("complete", "training"),
        )
        self.assertEqual(
            [r["status"] for r in job["checks"]], ["checking", "checked", "held"]
        )
        self.assertEqual(job["checks"][1]["pairs"], 75833)
        self.assertNotIn("private", json.dumps(job))
        stale = training(self.root, self.start + 310)
        self.assertEqual(stale["checks"][0]["status"], "quiet")
        self.assertNotIn("training", [r["status"] for r in stale["specialists"]])

    def test_verification_without_core_and_later_confirmed_outcome(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        log = path / "us-confirm-scans.log"
        log.write_text(
            "2026-12-23 14:01:00,100 7/7 2026-11-03 12:00:00+00:00 complete\n"
        )
        (path / "us-confirm-short.log").write_text("Approved hours 1 to 3 only: True\n")
        (path / "us-select-gusts.log").write_text(
            "2026-12-23 14:01:00,100 Gust distribution 9/8 loss private"
        )
        job = training(self.root, self.start)
        self.assertEqual((job["members"], job["specialists"], job["step"]), ([], [], 0))
        self.assertEqual(job["checks"][0]["status"], "passed")
        self.assertIsNone(job["total"])

    def test_long_networks_get_separate_denominators_and_no_stale_gpu_status(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        log = path / "us-long84_full.log"
        log.write_text(
            "2026-12-23 14:00:01,200 Neural network training device mps\n"
            "2026-12-23 14:00:11,201 step 200/12000 lr 0.001 loss private\n"
        )
        os.utime(log, (self.start, self.start))
        job = training(self.root, self.start + 12)
        self.assertEqual(job["step"], 0)
        rows = job["extension"]
        self.assertEqual(sum(row["total"] for row in rows), 37500)
        self.assertEqual([row["status"] for row in rows], ["training", "planned", "planned"])
        self.assertEqual((rows[0]["device"], rows[0]["step"]), ("GPU", 200))
        self.assertNotIn("private", json.dumps(job))
        self.assertEqual(training(self.root, self.start + 301)["extension"][0]["status"], "quiet")

    def test_satellite_dates_and_cloud_training_steps_are_separate(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        scans = path / "us-echo_satellite.log"
        scans.write_text("40/96 checked, 37 usable, private\n41/96 checked, 49 usable, x\n")
        fit = path / "us-echo_background.log"
        fit.write_text("Neural network training device mps\n2026-12-24 12:04:21,310 step 100/14400 lr 0.001 loss private\n")
        motion = path / "us-echo_motion.log"
        motion.write_text(fit.read_text().replace("step 100", "step 200"))
        for file in (fit, scans, motion):
            os.utime(file, (self.start, self.start))
        result = training(self.root, self.start + 12)["radar_growth"]
        self.assertEqual(result["scans"]["usable"], 37)
        self.assertEqual(result["scans"]["step"], 40)
        self.assertEqual(result["scans"]["status"], "collecting")
        self.assertEqual(result["background"]["device"], "GPU")
        self.assertEqual(result["background"]["step"], 100)
        self.assertEqual(result["motion"]["step"], 200)
        self.assertEqual(result["motion"]["name"], "Cloud motion")
        expanded = path / "us-echo_expanded.log"
        expanded.write_text(fit.read_text().replace("step 100", "step 300"))
        os.utime(expanded, (self.start, self.start))
        additional = training(self.root, self.start + 12)["radar_growth"]["additional"]
        self.assertEqual(additional["name"], "Expanded cloud fit")
        self.assertEqual(additional["step"], 300)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(training(self.root, self.start + 310)["radar_growth"]["scans"]["status"], "quiet")

    def test_deduplicates_storm_archive_handoff_and_separates_optimizer_steps(self) -> None:
        path = self.root / "conus/training/mac/logs"
        path.mkdir(parents=True)
        local = self.root / "us-storm-first.log"
        remote = path / "us-stormscana.log"
        log = "2026-12-23 18:30:04,373 "
        local.write_text(log + "1/8 2022-01-01 +02h saved\n")
        remote.write_text(
            log + "1/8 2022-01-01 +02h cached\n" + log + "2/8 2022-01-02 +12h no target\n"
            + log + "3/8 2022-01-03 +05h saved\n" + log + "9/8 2022-01-04 +07h private\n"
        )
        for f in (local, remote):
            os.utime(f, (self.start, self.start))
        row = training(self.root, self.start + 60)["radar_growth"]
        self.assertEqual((row["scanned"], row["matched"], row["total"]), (3, 2, 8))
        self.assertEqual(row["status"], "collecting")
        self.assertIsNone(row["network"])
        self.assertNotIn("private", json.dumps(row))
        self.assertEqual(training(self.root, self.start + 310)["radar_growth"]["status"], "quiet")

    def test_extra_radar_sources_are_separate_from_validation_and_training(self) -> None:
        logs = self.root / "conus/training/mac/logs"
        logs.mkdir(parents=True)
        prefix = "2026-12-23 18:30:04,373 "
        for name, line in {
            "radar-train0": "21/23 2022-01-01 ABR +2h saved\nArchive retrieval finished {}",
            "radar-train1": "11/23 2024-01-01 TWX +12h saved\n",
            "radar-check1": "91/99 2026-01-01 TWX +12h saved\n",
            "radar-check2": "15/30 2026-02-03 TWX +3h saved\n",
            "radar-check3": "25/30 2026-06-01 TWX +3h saved\nArchive retrieval finished {}",
            "radar-check4": "28/30 2024-06-01 TWX +3h saved\n",
            "detail-check": "Measured detail improved True, passes echo tests False, approved False",
            "track-check": "Measured detail improved True, passes echo tests True, tracking approved True",
            "expanded-check": "Expanded radar forecast approved False",
        }.items():
            f = logs / f"us-{name}.log"
            f.write_text(prefix + line)
            os.utime(f, (self.start, self.start))
        job = training(self.root, self.start + 60)
        row = job["radar_growth"]["extra_sites"]
        self.assertEqual((row["step"], row["total"], row["status"]), (34, 46, "collecting"))
        test = job["radar_growth"]["test_sites"]
        self.assertEqual((test["step"], test["total"], test["status"]), (45, 60, "collecting"))
        self.assertIsNone(job["radar_growth"]["expanded"])
        self.assertEqual(job["step"], 0)
        self.assertEqual(
            {c["name"]: c["status"] for c in job["checks"]},
            {"Radar detail": "held", "Storm tracks": "passed", "Additional radars": "held"},
        )
        late = training(self.root, self.start + 310)
        self.assertEqual(late["radar_growth"]["extra_sites"]["status"], "quiet")

    def test_new_observation_checks(self) -> None:
        logs = self.root / "conus/training/mac/logs"
        logs.mkdir(parents=True)
        a = logs / "us-verify84.log"
        b = logs / "us-stormverify.log"
        a.write_text("test through F84, 196/225 launches\nExtension eligible True\n")
        b.write_text("Radar evaluation 25/295 dates\n")
        for f in (a,b):
            os.utime(f, (self.start,self.start))
        rows = training(self.root,self.start+10)["checks"]
        self.assertEqual([(x["status"],x["step"],x["unit"]) for x in rows],
                         [("passed",225,"runs"),("checking",25,"dates")])
        b.write_text(b.read_text()+"Radar verification.json approved=False\n")
        self.assertEqual(training(self.root,self.start+10)["checks"][1]["status"],"held")
        clouds = logs / "us-echo-retest.log"
        clouds.write_text("Cloud evaluation 310/310 dates\nCloud forecast approved=True\n")
        row = training(self.root, self.start + 10)["checks"][-1]
        self.assertEqual((row["name"], row["status"], row["step"]),
                         ("Continental echoes", "passed", 310))
        sample = logs / "us-echo-reserved.log"
        sample.write_text("Reserved observations 205/2429 checked\n")
        os.utime(sample, (self.start, self.start))
        row = training(self.root, self.start + 10)["checks"][-1]
        self.assertEqual((row["status"], row["step"], row["unit"]), ("checking", 205, "cases"))
        sample.write_text("Reserved observations 2429/2429 checked\n")
        self.assertEqual(training(self.root, self.start + 10)["checks"][-1]["status"], "checked")
        extra = logs / "us-echo-extra.log"
        extra.write_text("Reserved observations 48/5190 checked\n")
        pooled = logs / "us-echo-challenge.log"
        pooled.write_text("Reserved observations 3470/3470 checked\n")
        decision = logs / "us-echo-paired.log"
        decision.write_text("Cloud evaluation 680/680 launches\nCloud forecast approved=True\n")
        os.utime(extra, (self.start, self.start))
        rows = training(self.root, self.start + 10)["checks"]
        self.assertIn(("Expanded cloud test", "passed", "runs"),
                      [(r["name"], r["status"], r["unit"]) for r in rows])
        self.assertEqual([r["status"] for r in rows[-2:]], ["checking", "checked"])

    def test_shared_page_extension(self) -> None:
        shared = (Path(__file__).parents[1] / "web/static/dashboard.html").read_text()
        page = dashboard_html(shared)
        self.assertEqual(page.count("plains-monitor.js"), 1)
        self.assertEqual(page.count("wx:dashboard"), 1)
        self.assertEqual(page.count("plains-monitor.css"), 1)
        self.assertEqual(page.count("disk.plains_forecasts"), 1)
        self.assertEqual(page.count("disk.plains_work"), 1)
        self.assertNotIn("plains-monitor.js", shared)
