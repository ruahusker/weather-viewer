"""The next radar sample has distinct times and a fixed site schedule."""

import itertools
import json
import unittest
from collections import Counter
from pathlib import Path

from scripts.fart_moisture import storm_holdout as h


class StormHoldout(unittest.TestCase):
    def test_calendar_hash_clock_and_balance(self) -> None:
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/fart-reflectivity-sequences-20261227.json"
        )
        self.assertEqual(
            h.sha(path),
            "8dbc6dd9083a82c25123f937457bb1120d36d120797e223c334936db93fbd634",
        )
        doc = json.loads(path.read_text())
        self.assertEqual(tuple(doc["leads"]), h.LEADS)
        self.assertEqual(doc["hours"], 3)
        times = [v["valid"] for v in doc["design"]]
        self.assertEqual(len({t // 24 for t in times}), 120)
        self.assertEqual(set(Counter(h.stamp(t).month for t in times).values()), {10})
        self.assertTrue(all(b - a >= 3 for a, b in itertools.pairwise(times)))
        sites = Counter()
        for v in doc["design"]:
            self.assertEqual(h.stamp(v["valid"]).isoformat(), v["utc"])
            self.assertEqual(len(set(v["sites"])), 6)
            sites.update(v["sites"])
            for i, s in enumerate(v["sites"]):
                for k in v["sites"][:i]:
                    self.assertGreater(h.storm_spatial.separation(s, k), 350)
        self.assertEqual(len(sites), 106)
        self.assertEqual(set(sites.values()), {6, 7})

    def test_buffer_applies_to_entire_sequence(self) -> None:
        start = h.hour(h.datetime(h.END, 1, 6, tzinfo=h.UTC))
        blocked = set(range(start, start + 340 * 24, 13))
        windows = h.windows(blocked)
        self.assertTrue(
            all(
                min(abs(t - u) for t in range(a, a + 3) for u in blocked) > 3
                for a in windows
            )
        )
