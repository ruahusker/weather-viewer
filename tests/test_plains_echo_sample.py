"""The private echo diagnostic may observe forecasts but must never alter publication."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from pipeline.plains import publish


class EchoSample(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stamp = "2026122707"
        self.directory = self.root / "experiments" / "tracked" / self.stamp
        self.enterContext(patch.object(publish, "IS_LIVE", True))
        self.enterContext(patch.object(publish, "PRIVATE", self.root))
        self.space = self.enterContext(
            patch.object(publish.shutil, "disk_usage", return_value=Mock(free=50 << 30))
        )
        self.growth = {
            "reflectivity": np.array([17.75, -32, 40], "f"),
            "refl_1km": np.array([np.nan, -32, 35.2], "f"),
        }
        self.final = np.array([22, 7.5, 31.75], "f")
        for v in [*self.growth.values(), self.final]:
            v.setflags(write=False)

    def take(self, h: int = 4) -> None:
        publish.sample_tracked_echo(self.stamp, h, self.growth, self.final)

    def test_disabled_by_default(self) -> None:
        self.take()
        self.assertEqual(list(self.root.iterdir()), [])
        self.space.assert_not_called()

    def test_opt_in_specific_issue_and_headroom(self) -> None:
        self.directory.mkdir(parents=True)
        for h in [0, 3, 13, 60]:
            self.take(h)
        publish.sample_tracked_echo("2026122706", 7, self.growth, self.final)
        with patch.object(publish, "IS_LIVE", False):
            self.take()
        self.space.assert_not_called()
        self.space.return_value.free = 31 << 30
        self.take()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_identical_arrays_retained_once(self) -> None:
        self.directory.mkdir(parents=True)
        self.take(12)
        path = self.directory / "f12.npz"
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        publish.sample_tracked_echo(self.stamp, 12, self.growth, self.final + 1)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(str(saved["issue"]), self.stamp)
            self.assertEqual(int(saved["lead"]), 12)
            for key, field in [("tracked", "reflectivity"), ("low", "refl_1km")]:
                np.testing.assert_array_equal(saved[key], self.growth[field])
            np.testing.assert_array_equal(saved["composite"], self.final)
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_output_error_cannot_break_forecast_or_leave_partial_sample(self) -> None:
        self.directory.mkdir(parents=True)
        with (
            patch.object(publish.np, "savez", side_effect=OSError("test failure")),
            self.assertLogs(publish.LOG, level="WARNING"),
        ):
            self.take()
        self.assertEqual(list(self.directory.iterdir()), [])
