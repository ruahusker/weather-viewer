"""Checks for the separate scorer of the national storm decision trial."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_brief as brief
from scripts.fart_agent import national_evaluate as score
from scripts.fart_agent import national_gallery as gallery
from scripts.fart_agent import national_maps as plots
from scripts.fart_agent import national_packet as n


class NationalVerification(unittest.TestCase):
    def test_registration_is_required(self) -> None:
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            proof = f.record(
                home / "sealed.json",
                {"issue": n.STAMP, "plan": "b" * 64, "time": n.START.isoformat()},
            )
            with patch.object(score.grids, "Reader") as reader:
                with self.assertRaises(ValueError):
                    score.reference(home, proof, home)
                reader.assert_not_called()
            with self.assertRaises(ValueError):
                score.observe(home, n.START)
            with self.assertRaises(ValueError):
                score.compare(home, proof, home, proof, 3, True)

    def test_inactive_cells_stay_missing(self) -> None:
        shape = (51, 73)
        active = np.ones(shape, bool)
        active[20:25, 28:39] = False
        active[:10, :10] = False
        compact = np.arange(active.sum(), dtype="f")
        full = score.expand(active, compact)
        np.testing.assert_array_equal(full[active], compact)
        self.assertTrue(np.isnan(full[~active]).all())
        layers = score.expand(active, np.stack([compact] * 4), -32)
        self.assertEqual(layers.shape, (4, *shape))
        self.assertTrue((layers[:, ~active] == -32).all())
        with self.assertRaises(ValueError):
            score.expand(active, compact[:-1])

    def test_agreement_counts_and_matched_area(self) -> None:
        shape = (64, 72)
        active = np.ones(shape, bool)
        active[:8, :15] = False
        first = np.zeros(shape, "f")
        first[30:40, 30:40] = 25
        first[35:40, 32:36] = 42
        first[9:15, 45:49] = np.nan
        raw = first[active]
        pred = {
            name: np.repeat(np.nan_to_num(raw[None], nan=38.0), 2, axis=0)
            for name in e.NAMES
        }
        marks = np.zeros(shape, bool)
        marks[50:54, 50:54] = True
        pred["physics"][0, marks[active]] = 35.0
        pred["r29a"][0, marks[active]] = 35.0
        pred["r29a"][1] = 0.0
        pred["agent"][1, marks[active]] = 20.0
        obs = [dict.fromkeys(e.RADAR, raw)] * 2
        arms = {
            k: dict(dict.fromkeys(e.RADAR, v), coverage=np.ones_like(v))
            for k, v in pred.items()
        }
        report, stats = score.radar(active, arms, obs)
        d = report["reflectivity"]["20"]["1"]
        self.assertEqual(d["agent"]["fss33"], 1.0)
        self.assertGreater(d["agent-physics"]["fss33"], 0.0)
        self.assertTrue(d["agent-physics"]["within_limits"])
        self.assertEqual(d["physics"]["measured"], active.sum() - 24)
        self.assertEqual(d["physics"]["false"], 16)
        self.assertEqual(d["physics"]["hits"], 100)
        self.assertEqual(report["reflectivity"]["20"]["2"]["r29a"]["hits"], 0)
        self.assertEqual(report["reflectivity"]["20"]["pooled"]["agent"]["false"], 16)
        c = stats["reflectivity"]["1"]["paired"]["agent-physics"]["20"]
        self.assertEqual(c["changes"]["false_removed"], 16)
        self.assertEqual(c["equal_area"]["physics"]["forecast"], 100)
        self.assertEqual(c["equal_area"]["agent"]["forecast"], 100)
        self.assertEqual(
            stats["reflectivity"]["2"]["paired"]["agent-r29a"]["20"]["equal_area"][
                "agent"
            ]["forecast"],
            0,
        )
        self.assertEqual(
            stats["reflectivity"]["1"]["coverage"]["one_or_both_weak"]["agent"][
                "measured"
            ],
            0,
        )
        self.assertEqual(report["reflectivity"], report["refl_1km"])

    def test_station_index_preserves_original_ids(self) -> None:
        points = (
            np.array(
                [
                    [0.0, 0.0],
                    [2.0, 1.0],
                    [2.0, 0.0],
                    [3.0, 1.0],
                    [-1.0, 0.0],
                    [1.0, 1.0],
                    [0.3, 1.2],
                ]
            )
            + f.PAD
        )
        indices = np.array([[0, 1, -1], [2, 3, 4]])
        catalog = [{"asos": i != 5} for i in range(len(points))]
        ids, cells = score.station_index(points, catalog, indices)
        np.testing.assert_array_equal(ids, [0, 1, 6])
        np.testing.assert_array_equal(cells, [0, 4, 2])
        with self.assertRaises(ValueError):
            score.station_index(points, catalog[:-1], indices)

    def test_never_impute_a_missing_gauge_interval(self) -> None:
        obs = np.array([[1.0, 1.0], [1.0, np.nan], [1.0, 1.0], [1.0, 1.0]])
        forecast = np.array([[1.0, 2.0, 10.0]] * 4)
        arms = {k: dict.fromkeys(e.SCORED, forecast) for k in e.NAMES}
        reports = dict.fromkeys(e.SCORED, obs)
        result = score.weather(arms, reports, np.array([1, 0]))
        control = result["precip_mm"]["physics"]
        self.assertEqual(control["total"]["n"], 1)
        self.assertEqual(control["total"]["bias"], 4)
        self.assertEqual(control["pooled"]["n"], 7)
        self.assertAlmostEqual(control["pooled"]["mae"], 4 / 7)
        self.assertNotIn("total", result["temp_c"]["agent"])
        with self.assertRaises(ValueError):
            score.weather(arms, reports, np.array([-1, 1]))


class NationalMaps(unittest.TestCase):
    def test_gallery_cannot_offer_missing_observations(self) -> None:
        after = gallery.catalog(True)
        for key, spec in gallery.catalog(False).items():
            self.assertEqual(spec["arms"], ["physics", "agent"])
            self.assertEqual(len(spec["edges"]), len(spec["colors"]))
            self.assertEqual("radar" in after[key]["arms"], key in e.RADAR)
            self.assertEqual("r29a" in after[key]["arms"], key in e.MAPS.values())
        with self.assertRaises(ValueError):
            gallery.page(after, {}, {}, "")
        with patch.object(gallery, "geography", return_value=("dummy", [])):
            demo = {"x": {"arms": ["agent"]}}
            cards = {f"agent-x-{h}": "dummy" for h in range(1, 5)}
            page = gallery.page(demo, cards, {}, "</script>bad")
            self.assertNotIn("</script>bad", page)
            self.assertNotIn("__REVIEW_DATA__", page)
            self.assertIn("default-src 'none'", page)

    def test_missing_clear_and_outside_have_separate_colors(self) -> None:
        with patch.object(n, "SHAPE", (1, 6)):
            mask = np.array([[1, 1, 1, 1, 1, 0]], bool)
            z = np.array([np.nan, -32.0, 5.0, 20.0, 35.0], dtype="f")
            im = plots.native("reflectivity", z, mask)
            self.assertEqual(im.mode, "P")
            self.assertEqual(len(set(map(tuple, np.asarray(im.convert("RGB"))[0]))), 6)
            self.assertEqual(list(np.asarray(im)[0, 1:5]), [0, 1, 4, 7])
            with self.assertRaises(ValueError):
                plots.native("reflectivity", z[:-1], mask)
            with self.assertRaises(ValueError):
                plots.native("reflectivity", np.full(5, np.inf), mask)

    def test_peaks_require_real_echoes_inside_the_domain(self) -> None:
        values = np.zeros((100, 200), "f")
        values[2:27, 4:16] = 20
        values[36:54, 80:101] = 42
        values[80:95, 150:180] = 44
        values[98, 2:11] = 50
        values[65:99, 100:115] = np.nan
        active = np.ones_like(values, bool)
        active[:, 148:] = False
        result = brief.peaks(values, active)
        self.assertEqual([r[2] for r in result], [18 * 21, 25 * 12])
        for x, y, *_ in result:
            self.assertTrue(active[y, x])
            self.assertGreaterEqual(values[y, x], 20)
            neighborhood = values[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13]
            self.assertGreaterEqual((neighborhood >= 20).sum(), 12)
        with self.assertRaises(ValueError):
            brief.peaks(values, active, 8)


if __name__ == "__main__":
    unittest.main()
