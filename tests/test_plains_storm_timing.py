"""Timing checks independent of the actual forecast outcome inventory."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import evaluation
from scripts.fart_unified import arrays, choices, network, trio_maps, trio_score


def scene(t: int, h: int, loss: tuple[int, ...]) -> tuple:
    a = np.zeros((3, 128, 128), "f")
    a[0, 54:69, 26:51] = 24.0
    a[1, 54:69, 29:54] = 24.0
    a[2, 54:69, 32:57] = 24.0
    b = a.copy()
    b[2, 68:73, 32:57] = 22.0
    y = a.copy()
    for pos in loss:
        y[pos] = np.nan
    m = np.ones_like(a[0], bool)
    return evaluation.compare(
        y, np.stack([a, b], 1), h, t, "ABC", np.array([31, 41]), m, a <= 0
    )


class TimingTest(unittest.TestCase):
    def test_single_frame_counts_without_time(self) -> None:
        frames, moves = scene(481000, 34, (0, 1))
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(moves), 0)
        self.assertEqual(frames[0]["valid"], 481036)
        frames, moves = scene(481000, 34, (1,))
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["span"], 2)

    def test_join_without_motion_and_corruption(self) -> None:
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            counts = {}
            for t, n in [(101, 0), (102, 2)]:
                path = folder / f"{t}.npz"
                details = {"start": np.arange(3)}
                if n:
                    details["pair_start"] = np.arange(n)
                np.savez(path, **details)
                counts[str(t)] = {"sha": digest(path), "frames": 3, "transitions": n}
            joined = trio_score.join(folder, counts)
            self.assertEqual(len(joined["start"]), 6)
            self.assertEqual(len(joined["pair_start"]), 2)
            counts["101"]["transitions"] = 1
            with self.assertRaises(ValueError):
                trio_score.join(folder, counts)
            counts["101"]["transitions"] = 0
            (folder / "102.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                trio_score.join(folder, counts)

    def test_exclude_nearby_starts_as_whole_sequences(self) -> None:
        data = {
            "start": np.array([100, 233, 234, 235]),
            "pair_start": np.array([233, 234, 235]),
            "issue": np.arange(4),
            "pair_span": np.array([1, 2, 1]),
        }
        filtered = trio_score.separate(data, np.array([100]))
        np.testing.assert_array_equal(filtered["start"], [235])
        np.testing.assert_array_equal(filtered["issue"], [3])
        np.testing.assert_array_equal(filtered["pair_span"], [1])

    def test_early_radar_arm(self) -> None:
        x = np.ones((3, 32, 32, network.TOTAL), "f2")
        a = arrays.Launch(100, np.array(["RD1"] * 3), np.array([24, 25, 26]), x)
        m = trio_maps.allowed(a, True)
        self.assertTrue(m.data[..., : network.SKY].all())
        self.assertFalse(m.data[..., network.SKY :].any())
        self.assertTrue(trio_maps.allowed(a, False).data.all())
        a.leads[1] = 12
        with self.assertRaises(ValueError):
            trio_maps.allowed(a, False)

    def test_match_endpoint_by_coordinates_and_hour(self) -> None:
        n = 6
        s = np.repeat(["ABC", "DEF"], 3)
        h = np.array([20, 21, 22, 30, 31, 32])
        a = np.full((n, 128, 128), 10.0, "f")
        mask = np.ones_like(a, bool)
        p = (
            np.arange(n, dtype="f")[:, None, None, None]
            * np.ones((n, 32, 32, 6), "f")
            / 7.0
        )
        x = choices.Pair(101, s, h, a, a, mask, p)
        ix = np.array([5, 2])
        y = choices.Pair(101, s[ix], h[ix], a[ix], a[ix], mask[ix], p[ix])
        self.assertEqual(trio_maps.difference(x, y), (0, 0.0))
        y.p[1, 0, 0, 0] = 0.5
        self.assertEqual(trio_maps.difference(x, y)[0], 1)
        y.mask[1, 0, 0] = False
        with self.assertRaises(ValueError):
            trio_maps.difference(x, y)
        y.t = 103
        with self.assertRaises(ValueError):
            trio_maps.difference(x, y)


if __name__ == "__main__":
    unittest.main()
