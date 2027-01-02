"""Prevent FART's deployment snapshot from silently reducing its priority."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_fart_release import (
    OVERRIDE,
    PRIORITY,
    ROOT,
    check_resource_limits,
    digest,
    memory_profile,
    verify_pacific,
)


class ModelPriority(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("weather-plains.service", "weather-pipeline.service"):
            group = self.root / name
            group.mkdir()
            (group / "cpu.weight").write_text("200\n")
            (group / "io.weight").write_text("default 100\n")
        self.settings = {
            "DropInPaths": f"{OVERRIDE} {PRIORITY}",
            "MemoryHigh": str(14 << 30),
            "MemoryMax": str(15 << 30),
            "MemorySwapMax": "0",
            "CPUQuotaPerSecUSec": "3.500000s",
            "CPUWeight": "200",
            "IOWeight": "100",
            "Nice": "0",
        }

    def test_template_and_drop_in_agree(self) -> None:
        check_resource_limits(self.settings, self.root)
        unit = ROOT / "systemd"
        for p in (
            unit / "weather-plains.service",
            unit / PRIORITY.parent.name / PRIORITY.name,
        ):
            text = p.read_text().splitlines()
            for setting in ("CPUWeight", "IOWeight", "Nice"):
                self.assertEqual(
                    [s for s in text if s.startswith(setting + "=")],
                    [f"{setting}={self.settings[setting]}"],
                )
        self.assertGreater(PRIORITY.name, OVERRIDE.name)

    def test_memory_matches_the_pinned_release(self) -> None:
        profile = memory_profile("MemoryHigh=16G\nMemoryMax=17G\n")
        raised = self.settings | {
            "MemoryHigh": str(16 << 30),
            "MemoryMax": str(17 << 30),
        }
        check_resource_limits(raised, self.root, memory=profile)
        with self.assertRaises(ValueError):
            check_resource_limits(raised, self.root)
        with self.assertRaises(ValueError):
            check_resource_limits(self.settings, self.root, memory=profile)
        for extra in (
            "MemoryMax=15G",
            "MemoryMax=infinity",
            "MemoryMax=17G\nMemoryHigh=16G",
        ):
            with self.assertRaises(ValueError):
                memory_profile("MemoryHigh=16G\n" + extra)

    def test_regional_configuration_and_payload_are_pinned(self) -> None:
        verify_pacific(self.root, set(), {})
        rel = Path("plains/r38")
        folder = self.root / rel
        folder.mkdir(parents=True)
        for file in ("cloud", "motion", "steer", "spectral", "decoder"):
            (folder / f"{file}.pt").write_bytes(b"test")
        (folder / "settings.json").write_text("{}")
        manifest = folder / "release.json"
        spec = {
            "files": {p.name: digest(p) for p in folder.iterdir()},
            "version": "r38-pacific-1",
            "candidate": "test",
        }
        manifest.write_text(json.dumps(spec))
        files = {rel / p.name for p in folder.iterdir()}
        conf = {"WX_PLAINS_PACIFIC_R37": "1", "WX_PLAINS_PACIFIC_R38": digest(manifest)}
        verify_pacific(self.root, files, conf)
        for bad in ({}, {**conf, "WX_PLAINS_PACIFIC_R38": "bad"}):
            with self.assertRaises(ValueError):
                verify_pacific(self.root, files, bad)
        with self.assertRaises(ValueError):
            verify_pacific(self.root, files - {rel / "decoder.pt"}, conf)
        (folder / "decoder.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify_pacific(self.root, files, conf)

    def test_old_priority_and_unknown_overrides_are_rejected(self) -> None:
        for key, val in (
            ("DropInPaths", str(OVERRIDE)),
            ("DropInPaths", self.settings["DropInPaths"] + " extra.conf"),
            ("CPUQuotaPerSecUSec", "infinity"),
            ("CPUWeight", "40"),
            ("IOWeight", "10"),
            ("Nice", "10"),
            ("MemorySwapMax", "infinity"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_resource_limits(self.settings | {key: val}, self.root)

    def test_config_does_not_override_runtime_evidence(self) -> None:
        for name, file, bad in (
            ("weather-plains.service", "cpu.weight", "40"),
            ("weather-pipeline.service", "io.weight", "default 101"),
        ):
            p = self.root / name / file
            good = p.read_text()
            p.write_text(bad)
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_resource_limits(self.settings, self.root)
            p.write_text(good)
