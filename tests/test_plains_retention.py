"""Forecast retirement must preserve the six most recent usable runs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.plains import retention
from web import plains_monitor


class RetentionTests(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.public = self.root / "maps"
        self.grids = self.root / "grids"
        keep = patch.dict(retention.RETENTION, full_rendered=6)
        keep.start()
        self.addCleanup(keep.stop)
        self.runs = [
            "2026122313",
            "2026122315",
            "2026122317",
            "2026122318",
            "2026122321",
            "2026122322",
            "2026122400",
        ]
        for stamp in self.runs:
            self.pair(stamp)

    def pair(self, stamp: str, complete: bool = True) -> None:
        (self.public / stamp).mkdir(parents=True)
        (self.public / stamp / "run_meta.json").write_text(
            json.dumps(
                {
                    "run_id": stamp,
                    "model": "plains",
                    "is_complete": complete,
                }
            )
        )
        (self.grids / stamp).mkdir(parents=True)
        (self.grids / stamp / "index.json").write_text("{}")

    def test_success_retires_both_trees_and_reports_to_monitor(self) -> None:
        prior = self.runs[0]
        latest = self.runs[-1]
        report = retention.prune(self.public, self.grids, latest)
        self.assertEqual(report["removed"], [prior])
        self.assertFalse((self.public / prior).exists())
        self.assertFalse((self.grids / prior).exists())
        (self.root / "retention.json").write_text(json.dumps(dict(report, updated=42)))
        state = plains_monitor._retention(self.root, self.public)
        self.assertEqual(
            (state["paired"], state["limit"], state["unmatched"]), (6, 6, 0)
        )
        self.assertEqual((state["last_removed"], state["checked"]), (prior, 42))
        self.assertFalse(retention.prune(self.public, self.grids, latest)["removed"])
        self.assertEqual(retention.runs(self.grids, "index.json"), set(self.runs[1:]))

    def test_missing_map_recovers_orphan_only_behind_the_keep_window(self) -> None:
        for stamp in (self.runs[0], "2026122320"):
            if stamp not in self.runs:
                self.pair(stamp)
            (self.public / stamp).rename(self.root / stamp)
        report = retention.prune(self.public, self.grids, self.runs[-1])
        self.assertEqual(report["orphan_grids"], self.runs[:1])
        self.assertFalse((self.grids / self.runs[0]).exists())
        self.assertTrue((self.grids / "2026122320").exists())
        self.assertTrue((self.root / self.runs[0]).exists())

    def test_partial_future_malformed_and_symlinked_data_stay_out_of_retention(
        self,
    ) -> None:
        for stamp in ("2026122301", "2026122351", "2026122401", "archive"):
            self.pair(stamp, complete=stamp != "2026122301")
        (self.public / "2026122302").symlink_to(self.root)
        (self.grids / "2026122302").mkdir()
        (self.grids / "2026122302" / "index.json").touch()
        (self.grids / "2026122303").symlink_to(self.root)
        (self.grids / "2026122304").mkdir()
        (self.grids / "2026122304" / "index.json").symlink_to(self.root / "missing")
        latest = self.runs[-1]
        (self.grids / latest / "index.json").unlink()
        self.assertFalse(retention.prune(self.public, self.grids, latest)["removed"])
        self.assertTrue((self.public / self.runs[0]).exists())
        (self.grids / latest / "index.json").touch()
        self.assertEqual(
            retention.prune(self.public, self.grids, latest)["removed"], self.runs[:1]
        )
        for stamp in (
            "2026122301",
            "2026122351",
            "2026122401",
            "archive",
            "2026122302",
            "2026122303",
            "2026122304",
        ):
            self.assertTrue((self.grids / stamp).is_dir())

    def test_interrupted_grid_cleanup_retries_with_no_loss_of_current_pairs(
        self,
    ) -> None:
        real = retention._retire

        def interrupt(path: Path, stage: Path) -> None:
            if path.parent == self.grids:
                raise OSError("grid cleanup interrupted")
            real(path, stage)

        with (
            patch.object(retention, "_retire", side_effect=interrupt),
            self.assertLogs(retention.LOG, level="ERROR"),
        ):
            report = retention.prune(self.public, self.grids, self.runs[-1])
        self.assertEqual(report["failures"], 1)
        self.assertTrue((self.grids / self.runs[0]).exists())
        result = retention.prune(self.public, self.grids, self.runs[-1])
        self.assertEqual(result["orphan_grids"], self.runs[:1])
        self.assertEqual(retention.runs(self.grids, "index.json"), set(self.runs[1:]))
