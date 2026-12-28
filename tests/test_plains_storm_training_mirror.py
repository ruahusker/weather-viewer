"""The isolated radar mirror can supply only the signed source inventory."""

import tempfile
import unittest
from pathlib import Path

from scripts.fart_unified import training_mirror as m


class MirrorTests(unittest.TestCase):
    def test_training_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for key in (
                "v1/20200210.npz",
                "spatial-v1/train/site-6/volume/20241231.npz",
            ):
                a = p / key
                a.parent.mkdir(parents=True)
                a.touch()
                self.assertEqual(m.check(p, a), key)
            for key in (
                "v1/20250101.npz",
                "v1/20260101.npz",
                "v1/foo.npz",
                "spatial-v1/check/site-1/volume/20240210.npz",
            ):
                a = p / key
                a.parent.mkdir(parents=True, exist_ok=True)
                a.touch()
                with self.assertRaises(ValueError):
                    m.check(p, a)
            p1 = p / "v1/20200211.npz"
            p1.symlink_to("20200210.npz")
            with self.assertRaises(ValueError):
                m.check(p, p1)

    def test_original_path_restored(self) -> None:
        original = m.calendar.spatial.BASE
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError), m.private_files(root):
                pass
            d = m.tr.base(root) / "calendar"
            d.mkdir(parents=True)
            with self.assertRaises(RuntimeError), m.private_files(root):
                self.assertEqual(m.calendar.spatial.BASE, d / "spatial-v1")
                raise RuntimeError
            self.assertEqual(original, m.calendar.spatial.BASE)
