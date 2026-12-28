"""Check the independently recorded FART comparison grid inventory."""

from __future__ import annotations

import hashlib
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.fart_astra import prevalid


class PrevalidChecks(unittest.TestCase):
    def setUp(self) -> None:
        def read(name: str, h: int) -> np.ndarray:
            return np.array([len(name), h], dtype="<i2")

        self.reader = SimpleNamespace(storage=SimpleNamespace(read=read))
        self.rows = {
            k: {
                str(h): hashlib.sha256(read(k, h).tobytes()).hexdigest()
                for h in range(1, 13 if k == "refl_1km" else 25)
            }
            for k in prevalid.FIELDS.values()
        }

    def test_complete(self) -> None:
        tally = prevalid.check_rows(self.reader, self.rows)
        self.assertEqual(tally["refl_1km"], 12)
        self.assertEqual(sum(tally.values()), 276)

    def test_changed_or_missing(self) -> None:
        self.rows["pop_1h"] = {}
        with self.assertRaisesRegex(ValueError, "fields"):
            prevalid.check_rows(self.reader, self.rows)
        del self.rows["pop_1h"]
        h = self.rows["reflectivity"].pop("2")
        with self.assertRaisesRegex(ValueError, "hours"):
            prevalid.check_rows(self.reader, self.rows)
        self.rows["reflectivity"]["2"] = self.rows["reflectivity"]["1"]
        self.assertNotEqual(h, self.rows["reflectivity"]["2"])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            prevalid.check_rows(self.reader, self.rows)
