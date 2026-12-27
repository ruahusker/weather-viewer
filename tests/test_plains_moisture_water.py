"""Water vapor experiments must preserve source timing and blinded controls."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture.water_channels import clock, matched
from scripts.fart_moisture.water_matrix import draw, infrared, vapor

MID = "ABI-L2-CMIPC/2020/095/03/OR_ABI-L2-CMIPC-M6C09_G16_s20200950356172_e20200950358554_c20200950359075.nc"
TOP = MID.replace("C09_", "C08_").replace("58554", "58544").replace("59075", "59072")


class WaterChannels(unittest.TestCase):
    def test_channel_scene_time_and_spacecraft(self) -> None:
        deadline = clock("20200950359072")
        self.assertTrue(matched(TOP, MID, "08", deadline))
        self.assertFalse(matched(TOP, MID, "08", deadline - 0.1))
        for wrong in ("10", "09", "13", "8"):
            self.assertFalse(matched(TOP, MID, wrong, deadline))
        for before, after in (
            ("_G16", "_G19"),
            ("56172", "56173"),
            ("58544", "58145"),
            ("CMIPC", "CMIPF"),
            ("2020/095", "2020/093"),
        ):
            self.assertFalse(matched(TOP.replace(before, after), MID, "08", deadline))

    def test_site_subsample_precedes_inspection(self) -> None:
        a = draw(20240601, "LNX", 7000)
        np.testing.assert_array_equal(a, draw(20240601, "LNX", 7000))
        self.assertEqual(len(a), 512)
        self.assertTrue((np.diff(a) > 0).all())
        self.assertFalse(np.array_equal(a, draw(20240601, "TWX", 7000)))
        np.testing.assert_array_equal(draw(20240601, "ATX", 25), np.arange(25))

    def test_vapor_never_enters_ir_motion(self) -> None:
        rng = np.random.default_rng(791)
        data = rng.normal(-25, 8, (4, 180, 240)).astype("f")
        points = np.array([[77, 80], [100, 80], [118, 90]], "f")
        reference = infrared(data, 20, points, 3)
        data[[1, 3]] = np.nan
        blind = infrared(data, 20, points, 3)
        np.testing.assert_array_equal(reference, blind)
        self.assertGreater(np.abs(blind).sum(), 1)
        np.testing.assert_array_equal(blind[:, [1, 2, 8, 11, 17, 18, 24, 27]], 0)

    def test_motion_and_missing_support(self) -> None:
        raw = np.broadcast_to(
            np.array([-54, -28, -52, -28], "i1")[:, None, None], (4, 64, 64)
        ).copy()
        raw[2, :, 31] = -50
        raw[3, :, 31] = -26
        p = np.array([[60.0, 60.0], [0.0, 0.0], [-30.0, -80.0]], "f")
        delta = np.array([[2.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "f")
        x = vapor(raw, p, delta, 20)
        np.testing.assert_array_equal(x[1:], 0)
        np.testing.assert_allclose(x[0, 8:], [1.0, 1.0, 1.0, 0.5])
        raw[0, 30, 30] = -128
        np.testing.assert_array_equal(vapor(raw, p, delta, 20), 0)
        raw[0, 30, 30] = -54
        raw[2, 30, 31] = -128
        x = vapor(raw, p, delta, 20)
        np.testing.assert_array_equal(x[0, 8:], [1, 0, 0, 0])


class WaterComparisons(unittest.TestCase):
    def test_input_isolation_across_all_arms(self) -> None:
        from scripts.fart_moisture.water_fit import select

        x = np.random.default_rng(441).normal(size=(256, 185)).astype("f")
        for source, width in (
            ("weather", 97),
            ("infrared", 129),
            ("middle", 161),
            ("all", 185),
        ):
            for radar in (False, True):
                a = select(x, source, radar)
                hidden = x.copy()
                hidden[:, width:] = np.nan
                if source in ("middle", "all"):
                    hidden[:, 97:129] = np.nan
                if not radar:
                    hidden[:, 42:97] = np.nan
                np.testing.assert_array_equal(a, select(hidden, source, radar))
                self.assertEqual(a.shape, (256, 153))
                self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            select(x, "unknown", True)

    def test_nested_probabilities(self) -> None:
        import torch

        from scripts.fart_moisture.water_fit import COLUMNS, Model

        net = Model().eval()
        x = torch.randn(40, COLUMNS)
        p = net.forecast(x)
        self.assertTrue((p[:, 0] >= p[:, 1]).all())
        y = torch.zeros(40, 2)
        z = y.clone()
        z[:, 1] = 1
        torch.testing.assert_close(net.loss(x, y), net.loss(x, z))

    def test_paired_difference_keeps_valid_weeks_together(self) -> None:
        from scripts.fart_moisture.water_fit import SOURCES
        from scripts.fart_moisture.water_score import compare

        valid = np.repeat([0, 168, 336, 504], 8)
        truth = np.zeros(32)
        preds = {
            s: np.full(32, a)
            for s, a in zip(SOURCES, (0.4, 0.3, 0.2, 0.1), strict=True)
        }
        stats = compare(valid, truth, preds)
        self.assertEqual(stats["weeks"], 4)
        self.assertEqual(stats["pairs"]["middle"]["better_blocks"], 4)
        self.assertAlmostEqual(stats["pairs"]["middle"]["change"], -0.05)
        np.testing.assert_allclose(stats["pairs"]["all"]["interval"], [-0.03, -0.03])
