"""Checks for the numerical data behind the independent comparison maps."""

import base64
import io
import unittest

import numpy as np
from PIL import Image

from scripts.fart_astra import direct_gallery as g


def unpack(png: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(png))) as image:
        return np.asarray(image)


class GalleryTests(unittest.TestCase):
    def test_bins_exactly_preserve_boundaries(self) -> None:
        d = np.array(g.CUTS, dtype="f4")
        row = np.vstack([np.nextafter(d, -np.inf), d, np.nextafter(d, np.inf)])
        val = g.codes(row, np.ones(row.shape, bool))
        np.testing.assert_array_equal(val[0], np.arange(1, len(d) + 1))
        np.testing.assert_array_equal(val[1], val[0] + 1)
        np.testing.assert_array_equal(val[2], val[1])
        np.testing.assert_array_equal(val, unpack(g.png(val)))

    def test_missing_clear_and_high_are_distinguished(self) -> None:
        field = np.array([[np.nan, -32, 0, 4.99, 5, 20, 35, 80, 99]])
        mask = np.isfinite(field)
        np.testing.assert_array_equal(
            g.codes(field, mask), [[0, 1, 1, 1, 2, 5, 8, 15, 15]]
        )
        with self.assertRaises(ValueError):
            g.codes(field, np.ones(field.shape, bool))
        with self.assertRaises(ValueError):
            g.codes(field, mask.astype(int))
        with self.assertRaises(ValueError):
            g.codes(field, mask.T)
        with self.assertRaises(ValueError):
            g.png(np.zeros((1, 2, 4), "u1"))
        with self.assertRaises(ValueError):
            g.png(np.zeros((5, 5), "f4"))

    def test_common_coverage_and_channels(self) -> None:
        shape = (21, 22)
        truth = np.zeros(shape)
        start = truth.copy()
        truth[0, 2] = np.nan
        start[1, 3] = np.nan
        truth[2, 3:5] = [20, 35]
        start[2, 4] = 40
        base = np.zeros(shape)
        base[0, 2] = 35
        base[1, 3] = 35
        base[2, 3] = 20
        other = np.zeros(shape)
        other[2, 4:6] = [35, 30]
        pixels, stats = g.frame(truth, {"r29a": base, "astra": other}, start)
        decoded = unpack(pixels)
        self.assertEqual(decoded.shape, (*shape, 3))
        for pt in ((0, 2), (1, 3)):
            np.testing.assert_array_equal(decoded[pt], [0, 0, 0])
        np.testing.assert_array_equal(
            decoded[2, 3:6], [[5, 5, 1], [8, 1, 8], [1, 1, 7]]
        )
        for row in stats.values():
            self.assertEqual([q["measured"] for q in row], [truth.size - 2] * 3)
        self.assertEqual([q["forecast"] for q in stats["20"]], [1, 2, 1])
        self.assertEqual([q["hits"] for q in stats["20"]], [1, 1, 1])
        self.assertEqual([q["hits"] for q in stats["35"]], [0, 1, 1])
        self.assertEqual([q["far"] for q in stats["35"]], [None, 0, 0])
        self.assertEqual([q["far"] for q in stats["20"]], [0, 0.5, 0])

    def test_unknown_scores_are_not_encoded_as_zero(self) -> None:
        clear = np.zeros((21, 21))
        _, stats = g.frame(clear, {"r29a": clear, "astra": clear}, clear)
        for vals in stats.values():
            for row in vals:
                for k in ("far", "fss33", "pod", "csi"):
                    self.assertIsNone(row[k])
        with self.assertRaises(ValueError):
            g.frame(clear, {"astra": clear, "r29a": clear}, clear)
        with self.assertRaises(ValueError):
            g.frame(clear, {"r29a": clear, "astra": clear}, clear[1:])
