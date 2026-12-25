"""Progressive visibility, time-series reads and interrupted release recovery."""

from __future__ import annotations

import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException

from pipeline.plains import extended_grid, grids, phase, service, streaming
from pipeline.plains.publish import save_json
from web import plains


class ProgressiveTests(unittest.TestCase):
    def test_only_released_hours_reach_the_guide(self) -> None:
        changes = {"1": {"formation": 10}, "2": {"formation": 22}}
        counts = {"0": {}, "1": {}, "2": {}, "3": {}}
        source = dict(surface=1200, echo_changes=changes, volume_coverage=counts, phase_radar_cells={"1": 45})
        first = streaming.released_observations(source, 0)
        self.assertEqual(first["surface"], 1200)
        self.assertEqual(first["echo_changes"], {})
        self.assertEqual(first["phase_radar_cells"], {})
        self.assertEqual(first["volume_coverage"], {"0": {}})
        self.assertEqual(streaming.released_observations(source, 1)["echo_changes"], {"1": changes["1"]})
        self.assertEqual(streaming.released_observations(source, 84), source)
        self.assertEqual(len(source["volume_coverage"]), 4)

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stamp = "2026122402"
        self.root = Path(temp.name)
        self.public = self.root / "rendered" / "plains"
        self.private = self.root / "plains"
        self.work = self.root / "stage"
        self.work.mkdir()
        self.private.mkdir()
        self.public.mkdir(parents=True)
        self.update = streaming.Updating(self.private, self.public, self.stamp)
        for p in (
            patch.multiple(plains, DATA_DIR=self.root, RENDERED_DIR=self.public.parent),
            patch.multiple(grids, NATIONAL=True, HORIZON=60, PROJECTED=extended_grid,
                           BOUNDS=extended_grid.BOUNDS, mask=lambda: np.ones(7, bool)),
            patch.multiple(extended_grid, mask=lambda: np.ones(7, bool), cell_index=lambda *_: 3,
                           centers=lambda: (np.full(7, -96), np.full(7, 41)), zone=lambda _: "America/Chicago"),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.writer = grids.Writer(self.update.grid, horizon=84)
        plains._hours.cache_clear()
        self.addCleanup(plains._hours.cache_clear)

    def render(self, h: int) -> None:
        for name, value in (("temp_2m", 30+h), ("dewpoint_2m", 24), ("wind_speed", 15), ("wind_speed_dir", 201)):
            self.writer.add(name, h, np.full(7, value, "f"))
            if name.endswith("_dir"):
                continue
            files = self.work / name
            files.mkdir(exist_ok=True)
            (files / f"f{h:02d}.webp").write_bytes(b"abc" * 20)
            if name == "wind_speed":
                (files / f"f{h:02d}.wind.svg").write_bytes(b"abc" * 20)

    def commit(self, h: int) -> None:
        report = {
            "run_id": self.stamp, "model": "plains", "plains": {"profiles": False},
            "completed_fxx": list(range(h+1)), "is_complete": h == 84, "updating": h < 84,
        }
        save_json(self.work / "run_meta.json", report)
        self.update.commit(self.work, self.writer, Mock(), report, h)

    def test_simulation_evaluation_is_available_with_the_first_frame(self) -> None:
        (self.work / "simulation.json").write_text('{"approved":true}')
        self.render(0)
        self.commit(0)
        self.assertTrue((self.update.dest / "simulation.json").samefile(self.work / "simulation.json"))
        self.render(1)
        self.commit(1)
        self.assertEqual(json.loads((self.update.dest / "simulation.json").read_text()), {"approved": True})

    def test_simulated_grids_do_not_need_a_fabricated_hour_zero(self) -> None:
        self.writer.simulated_echoes = True
        for h in range(1, 13):
            self.writer.add("reflectivity", h, np.full(7, 5.0 + h, "f"))
        self.writer.finish(publish=False)
        self.writer.storage.verify("reflectivity", list(range(1, 13)))
        self.assertEqual(self.writer.hours["reflectivity"], list(range(1, 13)))

    def test_qualified_prefix_out_of_order_then_complete(self) -> None:
        self.render(0)
        self.render(2)
        self.assertEqual(self.update.next_ready(self.writer), 0)
        self.commit(0)
        response = plains.timeline(self.stamp, 41, -96)
        self.assertEqual(response.headers["cache-control"], "no-store")
        data = json.loads(response.body)
        self.assertEqual((data["horizon"], data["forecast_horizon"]), (0, 84))
        self.assertEqual(data["series"]["temp_2m"], [30])
        self.assertFalse((self.update.dest / "temp_2m/f02.webp").exists())
        with self.assertRaises(HTTPException):
            plains.point(self.stamp, 2, "temp_2m", 41, -96)
        earlier = plains.reader(self.stamp, "temp_2m", 0)
        self.writer.hours = {}
        self.render(1)
        for hours in self.writer.hours.values():
            hours.extend([0, 2])
        self.assertEqual(self.update.next_ready(self.writer), 2)
        self.commit(2)
        self.assertEqual(plains.reader(self.stamp, "temp_2m", 0).ready, 2)
        self.assertEqual(json.loads(plains.timeline(self.stamp, 41, -96).body)["series"]["temp_2m"], [30, 31, 32])
        for key in self.writer.hours:
            self.writer.hours[key].sort()
        for h in range(3, 85):
            self.render(h)
        self.assertEqual(self.update.next_ready(self.writer), 83)
        self.commit(83)
        self.writer.finish(publish=False)
        self.assertEqual(plains.reader(self.stamp, "temp_2m", 0).ready, 83)
        self.assertEqual(earlier.point("temp_2m", 0, 41, -96)["value"], 30)
        self.commit(84)
        self.assertFalse(self.update.lease.exists())
        streaming.recover_idle(self.private, self.public)
        final = json.loads(plains.timeline(self.stamp, 41, -96).body)
        self.assertEqual(final["series"]["temp_2m"], list(range(30,115)))
        self.assertTrue(final["is_complete"])

    def test_failure_retracts_only_our_partial_pair(self) -> None:
        old = self.public / "2026122401"
        old.mkdir()
        self.render(0)
        self.commit(0)
        self.render(1)
        (self.work / "wind_speed/f01.wind.svg").unlink()
        with self.assertRaises(ValueError):
            self.commit(1)
        self.assertEqual(plains.reader(self.stamp, "temp_2m", 0).ready, 0)
        self.assertFalse((self.update.dest / "wind_speed/f01.webp").exists())
        streaming.recover_idle(self.private, self.public)
        self.assertFalse(self.update.dest.exists())
        self.assertFalse(self.update.grid.exists())
        self.assertTrue(old.is_dir())

    def test_restart_recovers_when_previous_writer_releases_lock(self) -> None:
        self.render(0)
        self.commit(0)
        lease = self.private / streaming.LEASE
        with (self.private / ".publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cycles = 0

            def heartbeat(seconds: int) -> None:
                nonlocal cycles
                self.assertEqual(seconds, service.HEARTBEAT)
                cycles += 1
                if cycles == 1:
                    self.assertTrue(lease.exists())
                    self.assertTrue(self.update.dest.exists())
                    self.assertTrue(self.update.grid.exists())
                    launch.assert_not_called()
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    return
                raise StopIteration

            with (
                patch.multiple(service, PRIVATE=self.private, PUBLISHED=self.public),
                patch.object(service, "slot", return_value=(self.stamp, 16)),
                patch.object(service, "supervise") as launch,
                patch.object(service.time, "sleep", side_effect=heartbeat),
                self.assertRaises(StopIteration),
            ):
                service.serve()
        self.assertEqual(cycles, 2)
        self.assertFalse(lease.exists())
        self.assertFalse(self.update.dest.exists())
        self.assertFalse(self.update.grid.exists())
        launch.assert_called_once()

    def test_phase_read_never_requires_or_exposes_the_next_row(self) -> None:
        np.full((3, 7, 3), 145, "<u2").tofile(self.writer.folder / phase.FILE)
        x = phase.lookup(self.writer.folder, 7, 4, horizon=1, updating=True)
        self.assertEqual(x.shape, (1, 3))
        with self.assertRaises(ValueError):
            phase.lookup(self.writer.folder, 7, 4, horizon=1)
        with self.assertRaises(ValueError):
            phase.lookup(self.writer.folder, 7, 4, lead=2, horizon=1, updating=True)
