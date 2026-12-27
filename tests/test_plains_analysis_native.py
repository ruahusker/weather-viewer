"""The native-grid comparison uses the same weather independently of input order."""

import unittest

from scripts.fart_analysis.native import subset


class NativeSubset(unittest.TestCase):
    def test_preserves_sites_and_bands(self) -> None:
        jobs = [
            (s, day * 24 + 2, h, 3)
            for day in [4, 6]
            for h in (13, 22, 36, 51)
            for s in ("LGX", "INX")
        ]
        result = subset(jobs)
        self.assertEqual(result, subset(list(reversed(jobs))))
        self.assertEqual(len(result), 2)
        for rows in result.values():
            self.assertEqual(len(rows), 12)
            self.assertEqual(sum(h >= 36 for s, h in rows), 6)
            self.assertEqual(
                [h for s, h in rows if s == "LGX"], [h for s, h in rows if s == "INX"]
            )

    def test_reject_crossing_band_and_duplicates(self) -> None:
        for jobs in [
            [("CBX", 100, 34, 3)],
            [("CBX", 100, 37, 2)],
            [("DDC", 100, 36, 3)] * 2,
        ]:
            with self.assertRaises(ValueError):
                subset(jobs)
