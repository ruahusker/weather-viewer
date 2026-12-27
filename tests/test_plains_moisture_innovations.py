"""A pressure adjustment uses only available earlier FART forecasts and reports."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import innovation_input, pressure_offsets
from scripts.fart_moisture import innovation_predictors as p


class Updates(unittest.TestCase):
    def setUp(self) -> None:
        y, x = np.mgrid[35.0:40.1:1.0, -104.0:-94.0:1.0]
        locations = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        self.ops = p.Context(locations)
        issue = np.array([1020, 1036, 1092])
        lead = np.array([24, 48, 60])
        _, _, idx = pressure_offsets.offsets(issue, lead)
        current = np.zeros((3, 3, x.size, 5), "f")
        earlier = (
            np.broadcast_to(
                np.where(idx[..., None, None] < 0, np.nan, 0), (3, 3, 3, x.size, 5)
            )
            .astype("f")
            .copy()
        )
        self.h = innovation_input.History(
            issue, lead, current, earlier, current[:, :2].copy()
        )
        self.lon = x.ravel()

    def fields(self) -> dict[str, np.ndarray]:
        x, k = self.ops.matrix(self.h)
        self.assertTrue(np.isfinite(x).all())
        return dict(zip(k, x.transpose(2, 0, 1), strict=True))

    def test_timing_and_revisions(self) -> None:
        for a in self.fields().values():
            self.assertFalse(a.any())
        self.h.reports[:, 1, :, 4] = 6.0
        self.h.reports[:, 0, :, 4] = 3.0
        self.h.earlier[:, :, 2, :, 4] += 1.25
        m = self.fields()
        np.testing.assert_allclose(m["launch_miss6"], 6.0, atol=2e-5)
        np.testing.assert_allclose(m["trend_delta24"], 3.0, atol=2e-5)
        np.testing.assert_allclose(m["forecast_revision24"][:, 0], [-1.25, 0, 0])
        np.testing.assert_allclose(m["forecast_revision12"][:, 0], [-1.25, -1.25, 0])
        # A fake extra future arrival at F60 should make this unusable.
        self.h.earlier[2, 2, 2, :, :] = 1.0
        with self.assertRaises(ValueError):
            self.fields()

    def test_absent_reports_and_local_spike(self) -> None:
        self.h.reports[:] = np.nan
        for x in self.fields().values():
            self.assertFalse(x.any())
        self.h.reports[0, 1, 0, 4] = 300.0
        m = self.fields()
        self.assertLessEqual(m["launch_point"].max(), 14)
        self.assertLess(m["launch_miss6"].max(), 14)
        self.assertLess(m["domain_miss6"].max(), 1)

    def test_upstream_direction(self) -> None:
        center = 35
        self.h.current[:, 0, :, 2] = 36
        self.h.reports[:, 1, :, 4] = self.lon + 100
        w = self.fields()
        self.h.current[:, 0, :, 2] = -36
        e = self.fields()
        self.assertLess(w["shift_miss6"][0, center], e["shift_miss6"][0, center])
        np.testing.assert_allclose(w["wide_miss6"], e["wide_miss6"])
        # A uniform field must stay uniform in the interior.
        self.h.reports[:, 1, :, 4] = 1.5
        np.testing.assert_allclose(
            self.fields()["shift_miss6"][:, center], 1.5, atol=1e-5
        )
