"""Tests for the observation boundary of the private Astra replays."""

import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.fart_astra import archive
from scripts.fart_astra import observations as obs


class CausalInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.t = datetime(2026, 12, 28, 18, tzinfo=UTC)

    def test_revised_report(self) -> None:
        src = self.home / "asos.npy"
        np.save(src, np.zeros(1))
        cutoff = self.t.timestamp()
        os.utime(src, (cutoff, cutoff))
        self.assertEqual(obs.read(src, self.t, {}).shape, (1,))
        os.utime(src, (cutoff + 1, cutoff + 1))
        with self.assertRaises(ValueError):
            obs.read(src, self.t, {})
        self.assertIsNone(obs.read(src, self.t, {}, required=False))

    def test_coverage_before_scan_clock(self) -> None:
        info = {
            "time": self.t.isoformat(),
            "goes": {"end": self.t.isoformat(), "file": "ABI_G19_snapshot"},
            "radar": {"radar": {"end": self.t.isoformat()}},
        }
        a = np.zeros((194, 195))
        with patch.object(obs, "SIZE", (2, 3)):

            def snapshot() -> tuple:
                return obs.sensors(
                    {"metadata": json.dumps(info), "dbz": a, "abi": np.stack([a, a])},
                    self.t,
                )

            self.assertEqual(snapshot()[1].shape, (2, 2, 3))
            info["radar"]["radar"]["end"] = (self.t + timedelta(seconds=1)).isoformat()
            with self.assertRaises(ValueError):
                snapshot()
            info["radar"]["radar"]["end"] = self.t.isoformat()
            info["goes"]["end"] = (self.t - timedelta(minutes=21)).isoformat()
            with self.assertRaises(ValueError):
                snapshot()
            info["goes"] = {}
            with self.assertRaises(ValueError):
                snapshot()

    def test_volume_cutoff_and_missing(self) -> None:
        mask = np.array([[True, True], [False, True]])
        vals = np.array([-32, np.nan, 32], "f")

        def build(extra: int) -> np.ndarray:
            site = {
                "start": self.t.isoformat(),
                "end": (self.t + timedelta(seconds=600 + extra)).isoformat(),
            }
            np.savez(
                self.home / "radar-2026122818.npz",
                stamp="2026122818",
                sites=json.dumps({str(k): site for k in range(65)}),
                composite=vals,
                km=vals,
            )
            return obs.radar(self.home, self.t, mask, {})

        self.assertTrue(np.array_equal(build(0)[0, mask], vals, equal_nan=True))
        self.assertTrue(np.isnan(build(0)[0, 1, 0]))
        with self.assertRaises(ValueError):
            build(1)

    def test_history_bounds(self) -> None:
        tick = archive.CALENDAR[0]
        self.assertEqual(len(archive.CALENDAR), 30)
        for past in (0, 1, 2):
            p = archive.choose(
                self.home, self.home, tick, tick - past, {"radar": {}}, "ABR"
            )
            self.assertEqual(p.name, "ABR.npz")
        for past in (-1, 3):
            with self.assertRaises(ValueError):
                archive.choose(
                    self.home, self.home, tick, tick - past, {"radar": {}}, "ABR"
                )
        with self.assertRaises(ValueError):
            archive.choose(self.home, self.home, tick, tick, {}, "unknown-site")
