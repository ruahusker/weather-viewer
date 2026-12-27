"""Checks for the satellite scheduler's bounded JPSS subprocess."""

import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.satellite import atms_task as task


class MicrowaveTaskTests(unittest.TestCase):
    @patch.dict(task.os.environ, {"WX_ATMS_ENABLED": "1"})
    @patch.object(task.subprocess, "Popen")
    def test_optional_run_never_overlaps(self, start) -> None:
        v = task.MicrowaveTask(Path("test-data"))
        v.advance(0)
        child = start.return_value
        child.poll.return_value = None
        for sec in (30, 120, 180):
            v.advance(sec)
        start.assert_called_once()
        self.assertIn("pipeline.atms_feed", start.call_args.args[0])
        self.assertEqual(start.call_args.args[0][-1], "test-data")
        child.kill.assert_not_called()
        with self.assertLogs(task.LOG, level="WARNING"):
            v.advance(task.DEADLINE + 10)
        child.kill.assert_called_once()
        self.assertEqual(start.call_count, 1)
        child.poll.return_value = -9
        with self.assertLogs(task.LOG, level="WARNING"):
            v.advance(task.DEADLINE + 40)
        self.assertIsNone(v.process)
        v.advance(task.INTERVAL)
        self.assertEqual(start.call_count, 2)

    @patch.dict(task.os.environ, {"WX_ATMS_ENABLED": "1"})
    @patch.object(task.subprocess, "Popen", side_effect=OSError("Unavailable"))
    def test_spawn_failure_backoff(self, start) -> None:
        v = task.MicrowaveTask(Path("test-data"))
        with self.assertLogs(task.LOG, level="ERROR"):
            v.advance(10)
        v.advance(40)
        start.assert_called_once()
        self.assertIsNone(v.process)

    @patch.dict(task.os.environ, {"WX_ATMS_ENABLED": "off"})
    @patch.object(task.subprocess, "Popen")
    def test_disabled(self, start) -> None:
        v = task.MicrowaveTask(Path("test-data"))
        v.advance(task.INTERVAL)
        start.assert_not_called()
