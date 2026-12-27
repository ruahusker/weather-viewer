"""Validation boundaries for the separate three-hour reflectivity comparison."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import following_archive as datasets


class Following(unittest.TestCase):
    def test_entire_window_required(self) -> None:
        site = "ABR"
        anchor = np.array(datasets.following_inputs.center(site))
        job = {"offset": 2, "issue": 491000, "lead": 26}
        rows = [
            {
                "name": site,
                "valid": 491024 + k,
                "lead": 24 + k,
                "offset": k,
                "at": anchor,
                "support": np.ones((128, 128), bool),
                "reference": np.zeros((3, 128, 128), "f"),
            }
            for k in range(3)
        ]
        datasets.validate(rows, site, job)
        with self.assertRaises(ValueError):
            datasets.validate(rows[:2], site, job)
        for field, value in (
            ("name", "OAX"),
            ("valid", 491026),
            ("lead", 26),
            ("offset", 2),
            ("at", anchor + 1),
            ("support", np.zeros((128, 128), bool)),
            ("reference", np.full((3, 128, 128), np.nan)),
        ):
            alt = [rows[0], dict(rows[1], **{field: value}), rows[2]]
            with self.assertRaises(ValueError):
                datasets.validate(alt, site, job)

    def test_transition_and_equal_area(self) -> None:
        from scripts.fart_moisture import following_verify as score
        from scripts.fart_moisture.following_issue import NAMES

        a = np.full((128, 128), -32.0, "f")
        b = a.copy()
        a[36:56, 50:70] = 30.0
        b[36:56, 60:80] = 30.0
        a[:8] = np.nan
        b[-8:] = np.nan
        y = np.nan_to_num(a, nan=-32.0)
        x = np.nan_to_num(b, nan=-32.0)
        first = {
            "name": "ABR",
            "valid": 491024,
            "lead": 24,
            "offset": 0,
            "at": np.array([0, 0]),
            "maps": np.repeat(y[None], len(NAMES), axis=0),
            "support": np.ones(a.shape, bool),
            "prob": np.zeros((3, *a.shape), "f"),
        }
        second = {
            **first,
            "valid": 491025,
            "lead": 25,
            "offset": 1,
            "maps": first["maps"].copy(),
        }
        second["maps"][-1] = x
        current = score.single(second, b)
        self.assertEqual(current["scores"][-1, 1, 3], 400)
        self.assertEqual(current["scores"][0, 1, 3], 200)
        np.testing.assert_array_equal(current["placed"][0, 0, :3], [400, 400, 200])
        self.assertEqual(current["brier"][0, :, 0].sum(), 128 * 120)
        self.assertEqual(current["brier"][0, :, 3].sum(), 400)
        previous = score.pair(first, second, a, b)
        scores = previous["matched"][1, 0]
        np.testing.assert_array_equal(scores[0], [200, 200, 0])
        np.testing.assert_array_equal(scores[1], [200, 200, 200])
        np.testing.assert_array_equal(scores[2], [200, 0, 200])
        np.testing.assert_array_equal(previous["transition"][-1], np.full((2, 3), 200))
        self.assertEqual(previous["dynamic"][-1, 0], 128 * 112)
        with self.assertRaises(ValueError):
            score.pair(first, {**second, "lead": 30}, a, b)
        with self.assertRaises(ValueError):
            score.single({**second, "support": np.zeros(a.shape, bool)}, b)

    def test_missing_weather_methods(self) -> None:
        from scripts.fart_moisture import following_issue as issuance

        with self.assertRaises(ValueError):
            issuance.recipe("mixed")
        with self.assertRaises(ValueError):
            issuance.recipe("point-light")
        self.assertEqual(
            issuance.recipe("point-narrow"), issuance.echo_extent.designs()["narrow"]
        )

    def test_grouped_replay_symmetric(self) -> None:
        import json
        from unittest.mock import patch

        from scripts.fart_moisture import following_report as report
        from scripts.fart_moisture import following_verify as score
        from scripts.fart_moisture.following_issue import NAMES
        from scripts.fart_moisture.following_verify import pack

        frames = []
        pairs = []
        for t in (491024, 491400, 491784):
            for h in (24, 48):
                window = []
                for offset in range(3):
                    a = np.full((128, 128), -32.0, "f")
                    a[30:42, 10 + offset : 22 + offset] = 28.0
                    maps = np.repeat(a[None], len(NAMES), axis=0)
                    row = {
                        "name": "ABR",
                        "valid": t + offset,
                        "lead": h + offset,
                        "offset": offset,
                        "at": np.array([0, 0]),
                        "maps": maps,
                        "support": np.ones(a.shape, bool),
                        "prob": np.stack([(a >= 20).astype("f")] * 3),
                    }
                    frames.append(score.single(row, a))
                    for prev, y in window:
                        pairs.append(score.pair(prev, row, y, a))
                    window.append((row, a))
        x = {**pack(frames, ""), **pack(pairs, "pair_")}
        info = {
            "code": score.sha(score.Path(score.__file__)),
            "methods": NAMES,
            "totals": score.metrics.TOTALS,
        }
        record = {"scheduled": {"available_scans": 9}, "base_hours": [24, 48]}
        report.validate(x, info, record)
        with patch.object(report, "DRAWS", 100):
            g = report.group(x, x["lead"] >= 36, True)
            self.assertEqual(g["weeks"], 3)
            self.assertEqual(g["forecasts"], 9)
            self.assertEqual(g["difference20"]["r27e"]["fss33"], [0.0, 0.0, 0.0])
            self.assertEqual(g["placement20"]["previous"]["cases"], 9)
            self.assertEqual(g["brier"]["field_path"]["brier"], 0.0)
            m = report.movement(x, (x["pair_span"] == 1) & (x["pair_lead"] >= 36))
            self.assertEqual(m["pairs"], 6)
            self.assertEqual(m["methods"]["candidate"]["onset_csi"], 1.0)
            self.assertEqual(m["common"]["20"]["r27e"]["cleared"]["candidate"], 0.0)
            h = x["lead"] - x["offset"]
            p = x["pair_lead"] - x["pair_offset"]
            card = report.scorecard(x, h, p, 3)
            self.assertEqual(card["summary"]["decision"], "hold")
            self.assertEqual(card["late"]["movement20"]["pairs"], 6)
            self.assertEqual(card["late"]["two_hour20"]["pairs"], 3)
            self.assertEqual(card["late"]["equal_area20"]["change"], 0.0)
            # The original placement arrays are candidate first. The
            # decision card always reports a candidate minus reference.
            x["placed"][:, 0, 0, 3:7] = [9, 3, 10, 10]
            shifted = report.decision_group(x, h >= 36, p >= 36)
            self.assertAlmostEqual(shifted["equal_area20"]["change"], 0.6)
            self.assertEqual(shifted["equal_area20"]["reference"], 0.3)
            self.assertEqual(shifted["equal_area20"]["candidate"], 0.9)
            json.dumps(card, allow_nan=False)
            json.dumps((m, g), allow_nan=False)
        x["pair_span"][-1] = 4
        with self.assertRaises(ValueError):
            report.validate(x, info, record)
