"""Ensure native replay compression preserves every original file byte."""

from __future__ import annotations

import hashlib
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import pack_native


def sample() -> bytes:
    buf = BytesIO()
    rng = np.random.default_rng(44)
    a = rng.integers(0, 65536, size=(2, 128, 128, 14), dtype=np.uint16).view("f2")
    b = rng.integers(0, 2**32, size=(2, 128, 128), dtype=np.uint32).view("f")
    np.savez(
        buf,
        issue=12,
        method="none",
        site=["ABC", "DEF"],
        lead=[12, 29],
        weather=a,
        noise=b,
        mask=np.ones_like(b, bool),
    )
    return buf.getvalue()


class ReversibleTest(unittest.TestCase):
    def test_every_bit(self) -> None:
        raw = sample()
        packed = pack_native.pack(raw)
        self.assertEqual(pack_native.unpack(packed), raw)
        for text in (packed[:-3], packed + b"x", packed[1:]):
            with self.assertRaises(ValueError):
                pack_native.unpack(text)

    def test_restore_with_restart(self) -> None:
        raw = sample()
        h = hashlib.sha256(raw).hexdigest()
        with TemporaryDirectory() as d:
            path = Path(d) / "123.npz"
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                pack_native.swap(path, "0" * 64, False)
            self.assertEqual(path.read_bytes(), raw)
            pack_native.swap(path, h, False)
            self.assertFalse(path.exists())
            pack_native.swap(path, h, False)
            packed = path.with_suffix(".npz.delta")
            copy = packed.read_bytes()
            packed.write_bytes(copy[:-4])
            with self.assertRaises(ValueError):
                pack_native.swap(path, h, True)
            self.assertFalse(path.exists())
            packed.write_bytes(copy)
            with patch.object(pack_native.shutil, "disk_usage") as space:
                space.return_value.free = 3 * 2**30
                with self.assertRaises(RuntimeError):
                    pack_native.swap(path, h, True)
                space.return_value.free = 100 * 2**30
                pack_native.swap(path, h, True)
            pack_native.swap(path, h, True)
            self.assertEqual(path.read_bytes(), raw)

    def test_unrelated_archive_refused(self) -> None:
        buf = BytesIO()
        np.savez(buf, weather=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            pack_native.pack(buf.getvalue())


if __name__ == "__main__":
    unittest.main()
