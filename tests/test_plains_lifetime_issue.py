"""Blinded issuance uses one registered recipe, grid, order and precision."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import issue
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
