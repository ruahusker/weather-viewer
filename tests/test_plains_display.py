"""FART echo maps use scan coverage to set opacity without changing the grid."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from pipeline import config
from pipeline.plains import products, render


class EchoDisplay(unittest.TestCase):
    def setUp(self) -> None:
        self.area = np.ones((91, 115), bool)
        self.enterContext(patch.multiple(
            render, NATIONAL=False, HEIGHT=91, WIDTH=115, mask=lambda: self.area
        ))
        self.enterContext(patch.dict(config.COLOR_SCALES))
        products.register_scales(config.COLOR_SCALES)
        self.maps = render.Maps.__new__(render.Maps)
        self.maps.style = render.OverlayRenderer()
        self.sweep = np.full(self.area.shape, -32, np.float32)
        self.sweep[:, :20] = np.nan

    def image(
        self, key: str, lead: int, composite: np.ndarray | None = None
    ) -> np.ndarray:
        v = self.sweep[self.area]
        v.setflags(write=False)
        c = None if composite is None else composite[self.area]
        if c is not None:
            c.setflags(write=False)
        return np.asarray(self.maps.fill(key, v, lead=lead, reflectivity=c))

    def test_clear_air_and_missing_scans_are_transparent(self) -> None:
        self.sweep[35, 50] = 4.99
        for key in render.REFLECTIVITY:
            for lead in (0, 1, 12):
                with self.subTest(key=key, lead=lead):
                    self.assertFalse(self.image(key, lead).any())

    def test_echo_detail_in_the_interior_is_unchanged(self) -> None:
        self.sweep[35, 60:63] = (12, 52, 7)
        for key in render.REFLECTIVITY:
            with self.subTest(key=key):
                rgba = self.image(key, 12, self.sweep)
                self.assertEqual(np.count_nonzero(rgba[..., 3]), 3)
                self.assertTrue(np.all(rgba[35, 60:63, 3] == 255))
                self.assertFalse(np.array_equal(rgba[35, 60], rgba[35, 61]))
                np.testing.assert_array_equal(rgba, self.image(key, 0))

    def test_every_observed_echo_stays_visible_at_the_scan_limit(self) -> None:
        self.sweep[40:44, 20] = (5, 15, 35, 47)
        for key in render.REFLECTIVITY:
            with self.subTest(key=key):
                alpha = self.image(key, 0)[..., 3]
                self.assertTrue(0 < alpha[40, 20] < alpha[41, 20] < 255)
                self.assertTrue(np.all(alpha[42:44, 20] == 255))
                self.assertEqual(np.count_nonzero(alpha), 4)

    def test_forecast_edge_fades_across_sampled_cells_only(self) -> None:
        self.sweep[:, 20:] = 14
        for key in render.REFLECTIVITY:
            with self.subTest(key=key):
                row = self.image(key, 1, self.sweep)[45, :60]
                self.assertFalse(row[:21].any())
                self.assertTrue(np.all(np.diff(row[:, 3].astype(int)) >= 0))
                self.assertGreater(len(np.unique(row[:, 3])), 6)
                self.assertEqual(row[-1, 3], 255)
                self.assertTrue(np.all(row[row[:, 3] > 0, :3] == row[-1, :3]))

    def test_outer_base_band_requires_coverage_or_full_history(self) -> None:
        self.sweep[:, 20:31] = 22
        self.sweep[45, 45] = 22
        composite = np.full_like(self.sweep, np.nan)
        composite[:, 36:] = -32
        alpha = self.image("base_echo", 3, composite)[..., 3]
        self.assertFalse(alpha[:, :31].any())
        self.assertEqual(alpha[45, 45], 255)
        self.assertTrue(self.image("base_echo", 0, composite)[45, 20, 3])
        self.assertGreater(self.image("base_echo", 3, self.sweep)[45, 30, 3], 0)
        self.assertGreater(self.image("base_echo", 3)[45, 30, 3], 0)

    def test_intense_core_extending_to_edge_keeps_full_strength(self) -> None:
        self.sweep[35, 20:28] = 49
        self.sweep[53, 20] = 49
        self.sweep[70, 20] = 27
        for key in render.REFLECTIVITY:
            with self.subTest(key=key):
                alpha = self.image(key, 1, self.sweep)[..., 3]
                self.assertTrue(np.all(alpha[35, 20:28] == 255))
                self.assertGreaterEqual(alpha[53, 20], 25)
                self.assertEqual(alpha[70, 20], 0)

    def test_overlapping_radars_have_no_internal_seam(self) -> None:
        y, x = np.indices(self.area.shape)
        left = (y - 45) ** 2 + (x - 35) ** 2 <= 32**2
        right = (y - 45) ** 2 + (x - 79) ** 2 <= 32**2
        self.sweep[:] = np.where(left | right, 15, np.nan)
        for key in render.REFLECTIVITY:
            with self.subTest(key=key):
                alpha = self.image(key, 1, self.sweep)[..., 3]
                self.assertFalse(alpha[~(left | right)].any())
                self.assertTrue(np.all(alpha[45, 34:82] == 255))

    def test_rendered_forecast_preserves_the_exact_opacity_and_lead(self) -> None:
        self.sweep[:, 20:] = 15
        values = self.sweep[self.area]
        fields = {key: values for key in render.REFLECTIVITY}
        fields["echo_tops"] = np.full_like(values, 23000)
        self.maps.writer = Mock()
        self.maps.writer.add.side_effect = lambda key, lead, v: v
        self.maps.cities = Mock()
        with tempfile.TemporaryDirectory() as directory:
            self.maps.folder = Path(directory)
            with patch.object(render, "write_frame", wraps=render.write_frame) as save:
                self.maps.render(1, products.Hour(fields, {}))
            self.assertEqual(save.call_count, len(fields))
            for call in save.call_args_list:
                path = call.args[1]
                key = path.parent.name
                self.assertEqual(call.kwargs["webp_method"], int(key in render.REFLECTIVITY))
                if key in render.REFLECTIVITY:
                    expected = self.image(key, 1, self.sweep)
                    with Image.open(path) as result:
                        np.testing.assert_array_equal(result.convert("RGBA"), expected)

    def test_other_radar_products_keep_explicit_gap_markers(self) -> None:
        self.sweep[:] = np.nan
        for key in ("echo_tops", "vil", "hail", "precip_type"):
            with self.subTest(key=key):
                rgba = self.image(key, 0, self.sweep)
                np.testing.assert_array_equal(rgba[0, 0], (148, 158, 172, 52))
                self.assertFalse(rgba[0, 1].any())
