"""Admission rules for the optional second forecast history worker."""

import os
import unittest
from unittest.mock import patch

from pipeline.plains import publish, refl_flow_v4


class HistorySlots(unittest.TestCase):
    def test_extra_worker_requires_overlap_and_memory_headroom(self) -> None:
        with (
            patch.dict(os.environ, {"WX_PLAINS_GUST_WORKER": "0"}),
            patch.object(refl_flow_v4, "tile_workers", return_value=2) as check,
        ):
            self.assertEqual(publish.history_workers(True), 1)
            os.environ["WX_PLAINS_GUST_WORKER"] = "1"
            self.assertEqual(publish.history_workers(False), 1)
            check.assert_not_called()
            self.assertEqual(publish.history_workers(True), 2)
            check.assert_called_once_with(2)
            check.return_value = 1
            self.assertEqual(publish.history_workers(True), 1)
