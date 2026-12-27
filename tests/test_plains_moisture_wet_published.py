"""The displayed 24-hour chance must be consistent with all visible subperiods."""

import unittest
from collections import deque

import numpy as np

from scripts.fart_moisture.wet_published import verify


class Publication(unittest.TestCase):
    def test_overlap_and_order(self) -> None:
        day = np.array([100, 3300, 9000], dtype="i2")
        half = day - 50
        inch = day - 51
        six = deque([half] * 19)
        one = deque([inch] * 24)
        result = verify(day, one, six, half, inch)
        self.assertEqual(result["strict"], 3)
        self.assertEqual(result["values"], 3)
        for arr in (one, six):
            for j in (0, len(arr) // 2, len(arr) - 1):
                old = arr[j]
                arr[j] = day + 1
                with self.assertRaises(ValueError):
                    verify(day, one, six, half, inch)
                arr[j] = old
        with self.assertRaises(ValueError):
            verify(day, one, six, inch, half)
        with self.assertRaises(ValueError):
            verify(day, one, six, half, inch - 100)
        six.pop()
        with self.assertRaises(ValueError):
            verify(day, one, six, half, inch)
