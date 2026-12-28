"""Check signed boundary runs, masking, axis orientation and trace intensity."""

import unittest

import numpy as np

from scripts.fart_unified import continental_boundaries as edge


class Boundaries(unittest.TestCase):
    def test_axes_and_wet_side(self) -> None:
        x = np.full((7, 10), 12.0, "f")
        x[:4] = 22
        for i, a in enumerate((x, x.T)):
            for j, b in enumerate((34 - a, a)):
                valid = np.ones_like(b, bool)
                found = edge.stretches(b >= 20, valid)
                self.assertEqual(found.tolist(), [[10, i, j, 3, 0]])
                result = edge.sample(b, found[0], 20)
                self.assertEqual(result["matching"], 10)
                self.assertEqual(result["jump"], [10.0] * 3)
                self.assertEqual(edge.sample(34 - b, found[0], 20)["matching"], 0)

    def test_reversing_boundary_and_mask(self) -> None:
        x = np.zeros((2, 12), bool)
        x[0, :6] = True
        x[1, 6:] = True
        ok = np.ones_like(x)
        ok[0, 2] = False
        ok[1, 6:9] = False
        v = edge.stretches(x, ok)
        self.assertEqual(sorted(v[v[:, 1] == 0, 0].tolist()), [2, 3, 3])
        self.assertEqual(edge.stretches(x, np.zeros_like(ok)).shape, (0, 5))
        with self.assertRaises(ValueError):
            edge.sample(x, np.array([13, 0, 1, 0, 0]), 20)
