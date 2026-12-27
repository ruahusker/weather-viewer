"""Check independent survival, development-only curves and grouped diagnostics."""

import unittest
from dataclasses import replace

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import centers, examples, lifecycle, render, subgroups


class Regions(unittest.TestCase):
    def test_examples_rank_whole_episodes(self) -> None:
        n = 45
        scores = np.zeros((n, 2, 4, 17))
        scores[:, :, 1, 2] = 120
        scores[:, :, 1, 5] = 30
        scores[:, 0, 1, 4] = 5
        scores[::3, 1, 1, 4] = 15
        scores[1::3, 1, 1, 4] = np.arange(15)
        sample = {
            "primary": np.arange(n) < 42,
            "site": np.full(n, "ABR"),
            "base": np.full(n, 36),
            "start": np.arange(n) // 3,
            "offset": np.arange(n) % 3,
            "scores": scores,
            "system": np.full(n, 300),
            "edits": np.ones((n, 2, 2), int),
        }
        sample["system"][33:36] = 0
        sample["edits"][36:39] = 0
        sample["primary"][39] = False
        count, selected = examples.rank(sample)
        self.assertEqual(count, 11)
        self.assertEqual([item["start"] for item in selected], [1, 5, 9])
        self.assertAlmostEqual(selected[1]["change"], 5 / 90)

    def test_groups_follow_initial_size_before_echo_loss(self) -> None:
        # A large echo disappears over a month boundary. It belongs to
        # the first month for timing only, as does the size classification.
        t = int(np.datetime64("2026-03-31T23", "h").astype(int))
        scores = np.zeros((2, 2, 4, 17))
        scores[:, :, 1, 0] = 10000
        scores[0, :, 1, 1] = 500
        scores[1, :, 1, 2] = [12, 6]
        pair = np.zeros((1, 4, 3), int)
        pair[0, 0] = [20, 8, 6]
        data = {
            "site": np.array(["ABR", "ABR"]),
            "start": np.array([t, t]),
            "base": np.array([48, 48]),
            "offset": np.array([0, 1]),
            "scores": scores,
            "system": np.array([470, 0]),
            "pair_site": np.array(["ABR"]),
            "pair_start": np.array([t]),
            "pair_base": np.array([48]),
            "pair_span": np.array([1]),
            "pair_offset": np.array([1]),
            "pair_common": pair,
        }
        parts = subgroups.summarize(data)
        for k in ("large", "oct_mar", "central"):
            self.assertAlmostEqual(parts[k]["1"]["lingering"]["change"], -0.1)
        for k in ("clear", "apr_sep", "east", "west"):
            self.assertIsNone(parts[k]["1"]["lingering"]["change"])
        self.assertIsNone(parts["clear"]["detection"])
        self.assertAlmostEqual(parts["clear"]["false_extra"], -0.6)
        self.assertEqual(parts["all"]["scans"], 2)
        data["offset"][:] = 0
        with self.assertRaises(ValueError):
            subgroups.summarize(data)

    def test_only_late_cases_in_area_bins(self) -> None:
        area = np.repeat(centers.LIMITS[:-1], 101)
        p = np.zeros((len(area), 8))
        p[:, 2], p[:, 5], p[:, 3], p[:, 6], p[:, 4], p[:, 7] = (
            0.2,
            0.6,
            0.1,
            0.5,
            0.5,
            0.75,
        )
        p[::101] = 1
        lead = np.full(len(area), 36)
        lead[::101] = 24
        curves = centers.curves(area, p, lead)
        self.assertEqual(sum(r["cells"] for r in curves), 1000)
        self.assertEqual(curves[3]["center"], [0.12, 0.38, 0.28, 0.68])
        with self.assertRaises(ValueError):
            centers.curves(area, p, lead * 0)
        p[1, 7] = np.nan
        with self.assertRaises(ValueError):
            centers.curves(area, p, lead)


class Hybrid(unittest.TestCase):
    def setUp(self) -> None:
        self.zeros = np.zeros((80, 80), dtype="f")
        h = self.zeros + 22
        h[:, 40:] = 0
        self.frame = render.Frame(
            np.where(h > 0, h, CLEAR_DBZ),
            h >= 0,
            h,
            self.zeros - 1,
            self.zeros + 0.05,
            self.zeros - 1,
            self.zeros + 0.057,
            self.zeros,
            self.zeros,
            self.zeros,
        )

    def test_forecast_relative_to_area(self) -> None:
        p = np.zeros((80, 80, 8), "f")
        p[..., 2] = p[..., 5] = 0.015
        p[..., 3] = p[..., 6] = 0.092
        p[..., 4] = p[..., 7] = 0.466
        state = lifecycle.hybrid_state(self.frame, p)
        np.testing.assert_allclose(state.initiation, 0, atol=1.0e-6)
        np.testing.assert_allclose(state.duration, 0, atol=1.0e-6)
        p[..., 4] = p[..., 7] = 0.8
        raised = lifecycle.hybrid_state(self.frame, p)
        self.assertTrue((raised.duration > 0.9).all())
        np.testing.assert_array_equal(raised.initiation, state.initiation)
        with self.assertRaises(ValueError):
            lifecycle.hybrid_state(self.frame, p[1:])

    def test_can_protect_a_sparse_echo_without_seeding(self) -> None:
        state = lifecycle.State(self.frame, self.zeros, self.zeros + 1)
        rules = lifecycle.options()
        fixed = rules["cell"].apply(state, 48)
        wet = rules["shelter"].apply(state, 48)
        self.assertGreater(np.sum(wet >= 20), np.sum(fixed >= 20))
        np.testing.assert_array_equal(wet[:, 40:], fixed[:, 40:])
        dry = replace(state, duration=self.zeros - 1)
        np.testing.assert_array_equal(
            rules["cell"].apply(dry, 48), rules["shelter"].apply(dry, 48)
        )
        with self.assertRaises(ValueError):
            replace(rules["cell"], occupied=1.01)
        with self.assertRaises(ValueError):
            replace(rules["cell"], shelter=-0.1)


if __name__ == "__main__":
    unittest.main()
