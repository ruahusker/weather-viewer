"""The independent branch must never need the reference before joining."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import overlap_replay as flow


class OverlappedDraw(unittest.TestCase):
    def test_early_budget_has_every_required_position(self) -> None:
        rng = np.random.default_rng(188)
        dims = (128, 128)
        p, q = rng.random((2, *dims), dtype="f")
        area = rng.random(dims) > 0.15
        for h in (16, 30, 36, 60):
            early = flow.conservative(area, q, p, h)
            fields = [np.full(dims, x, "f") for x in (-32, 34.99, 35)]
            fields.append(rng.uniform(0, 60, dims).astype("f"))
            for b in fields:
                known = flow.sparse.needed(b, area, q, p, h)
                self.assertFalse(np.any(known & ~early))
                self.assertTrue(np.array_equal(known, early & (b < 35)))

    def test_repacking_a_larger_subset_cannot_use_fewer_tiles(self) -> None:
        for n in range(1, 6):
            for flags in itertools.product((0, 1, 2), repeat=n):
                small = [v == 2 for v in flags]
                big = [v > 0 for v in flags]
                for batch in (1, 2, 3, 7):

                    def size(use: list[bool], batch: int = batch) -> int:
                        return sum(m for _, m in flow.packed.groups(use, batch))

                    self.assertGreaterEqual(size(big), size(small))
                    self.assertGreaterEqual(size(small), sum(small))

    def test_preserve_control_to_full_precision(self) -> None:
        v = (np.zeros(4), np.ones(4), 2)
        flow.verify_pair(v, (v[0].copy(), v[1].copy(), 2))
        for bad in [(v[0], v[1], 3), (v[0] + 0.001, v[1], 2), (v[0], v[1] + 1e-12, 2)]:
            with self.assertRaises(ValueError):
                flow.verify_pair(v, bad)

    def test_fixed_length_history(self) -> None:
        a, b, c = [np.full((3, 3), n) for n in range(3)]
        history = flow.values((a, b), c)
        self.assertIs(history[0], b)
        self.assertIs(history[1], c)
        with self.assertRaises(ValueError):
            flow.values((a,), c)
        with self.assertRaises(ValueError):
            flow.values((a, b), c[:2])

    def test_memory_guard(self) -> None:
        with (
            patch.object(
                flow.Path, "read_text", return_value="MemAvailable: 4000000 kB"
            ),
            self.assertRaises(RuntimeError),
        ):
            flow.guard()
