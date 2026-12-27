"""Blinded issuance uses one registered recipe, grid, order and precision."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import issue, verify
from scripts.fart_moisture.following_inputs import center


class Issue(unittest.TestCase):
    def setUp(self) -> None:
        self.case = (
            "OAX",
            {"base": 13, "lead": 15, "issue": 500000, "primary": True},
            3,
        )
        maps = np.full((2, 128, 128), CLEAR_DBZ, "f")
        maps[:, 12:23, 25:31] = np.float32(18.141592)
        maps[:, 13:15, 25:26] = 41
        self.rows = [
            {
                "name": "OAX",
                "lead": 13 + i,
                "valid": 500013 + i,
                "offset": i,
                "at": np.array(center("OAX")),
                "maps": maps.copy(),
                "support": np.ones((128, 128), bool),
                "primary": True,
            }
            for i in range(3)
        ]

    def test_roundtrip_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b00000.npz"
            tag = issue.save(path, [self.case], "xyz", [self.rows])
            restored = issue.read(path, [self.case], "xyz", tag)
            np.testing.assert_array_equal(restored[0][1]["maps"], self.rows[1]["maps"])
            with self.assertRaises(ValueError):
                issue.read(path, [self.case], "other", tag)
            with self.assertRaises(ValueError):
                issue.save(path, [self.case], "xyz", [self.rows])
            with path.open("ab") as handle:
                handle.write(b"extra")
            with self.assertRaises(ValueError):
                issue.read(path, [self.case], "xyz", tag)

    def test_protected_maps(self) -> None:
        issue.inspect(self.rows, self.case)
        for key, value in [
            ("valid", 500020),
            ("primary", False),
            ("at", [400, 300]),
            ("maps", self.rows[1]["maps"].astype("f2")),
            ("support", np.zeros((128, 128), bool)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                issue.inspect(
                    [self.rows[0], self.rows[1] | {key: value}, self.rows[-1]],
                    self.case,
                )
        self.rows[-1]["maps"][1, 10, 10] = 20.1
        with self.assertRaises(ValueError):
            issue.inspect(self.rows, self.case)

    def test_identify(self) -> None:
        with self.assertRaises(ValueError):
            issue.recipe("select", "none", "", "a" * 64)
        with self.assertRaises(ValueError):
            issue.recipe("activate", "supply", "", "a" * 64)
        with self.assertRaises(ValueError):
            issue.recipe("activate", "none", "x", "a" * 64)
        registration = issue.recipe("activate", "none", "", "a" * 64)
        self.assertEqual(registration["frames"], 40320)
        self.assertEqual(registration["settings"]["keep"], 0)
        self.assertEqual(
            registration["generator"],
            registration["source"]["pipeline/plains/refl_gen.py"],
        )

    def test_missing_middle_scan_keeps_only_two_hour_pair(self) -> None:
        scans = {"OAX-500013": "z1", "OAX-500015": "z3"}
        truth = np.full((128, 128), -10, "f")
        truth[16:23, 21:31] = 21.0
        observations = [("radar1", "z1", truth), None, ("radar3", "z3", truth)]
        with patch.object(
            verify.following_verify, "observed", side_effect=observations
        ):
            single, steps, seen = verify.sequence(Path("."), self.rows, scans)
        self.assertEqual(len(single), 2)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["span"], 2)
        self.assertEqual(seen, {"OAX-500013": "radar1", "OAX-500015": "radar3"})
        for wrong in (
            {},
            scans | {"OAX-500014": "z2"},
            scans | {"OAX-500015": "changed"},
        ):
            with (
                patch.object(
                    verify.following_verify, "observed", side_effect=observations
                ),
                self.assertRaises(ValueError),
            ):
                verify.sequence(Path("."), self.rows, wrong)

    def test_repeat_leads_and_scan_audit(self) -> None:
        plan = []
        records = []
        pairs = []
        for base in (13, 16, 24, 36, 42, 48, 58):
            primary = base not in (16, 42)
            plan.append(("OAX", {"base": base, "primary": primary, "valid": 500015}, 3))
            info = {"site": "OAX", "start": 500013, "base": base, "primary": primary}
            records.extend(info | {"offset": i} for i in (0, 2))
            pairs.append(info | {"offset": 2, "span": 2})
        scans = {"OAX-500013": "z1", "OAX-500015": "z3"}
        verify.audit(plan, scans, scans, records, pairs)
        for err in (pairs[:-1], pairs + [pairs[0]], pairs[1:] + [pairs[1]]):
            with self.assertRaises(ValueError):
                verify.audit(plan, scans, scans, records, err)
        with self.assertRaises(ValueError):
            verify.audit(plan, scans, dict.fromkeys(scans, "same"), records, pairs)
        with self.assertRaises(ValueError):
            verify.audit(plan, scans, scans, records[1:], pairs)

    def test_blind_only_and_pinned_evaluation(self) -> None:
        record = verify.registration(
            "1" * 64, issue.recipe("small", "none", "", "0" * 64)
        )
        self.assertEqual(record["paired_weekly_draws"], 8000)
        self.assertIn("scripts/fart_lifetime/scoring.py", record["evaluation_code"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            (path / "observed").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "before making outcomes"):
                verify.register(path, "fake", path / "lock.json")
            with self.assertRaisesRegex(ValueError, "remain off"):
                issue.run(path.parent, record["protocol"], 1)
