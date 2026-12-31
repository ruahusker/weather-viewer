"""Unit tests for 100% observation-only `atms_temp_v1` 3D ocean sounding."""

from __future__ import annotations

import subprocess
import unittest
from datetime import UTC, datetime, timedelta

import numpy as np

from pipeline.plains import echo_scores
from pipeline.plains.atms_temp_v1 import (
    ATMS_TEMP_CHANNELS,
    decode_age_u8,
    decode_bt_u8,
    encode_age_u8,
    encode_bt_u8,
    in_v2_region,
    project_v2,
    rasterize_cycle_points,
)
from pipeline.plains.neural_atmos_v2 import NX_V2, NY_V2


class TestAtmsTempV1(unittest.TestCase):
    def test_quantization_roundtrip(self) -> None:
        bt = np.array([np.nan, 140.0, 212.3, 255.8, 310.0], dtype=np.float32)
        enc = encode_bt_u8(bt)
        self.assertEqual(enc[0], 0)
        dec = decode_bt_u8(enc)
        self.assertTrue(np.isnan(dec[0]))
        ok = np.isfinite(bt)
        self.assertLessEqual(float(np.max(np.abs(dec[ok] - bt[ok]))), 0.35)

        age = np.array([np.nan, -0.5, 0.0, 0.5, 4.25, 8.0, 9.0], dtype=np.float32)
        ae = encode_age_u8(age)
        self.assertEqual(ae[0], 0)
        self.assertEqual(ae[1], 0)
        self.assertEqual(ae[2], 0)
        self.assertEqual(ae[6], 0)
        ad = decode_age_u8(ae)
        ok_a = np.array([False, False, False, True, True, True, False])
        self.assertLessEqual(float(np.max(np.abs(ad[ok_a] - age[ok_a]))), 0.02)

    def test_in_v2_region_covers_pacific_and_atlantic(self) -> None:
        lats = np.array([45.0, 38.0, 5.0, 80.0])
        lons = np.array([-172.0, -50.0, -100.0, -100.0])
        mask = in_v2_region(lats, lons)
        self.assertTrue(bool(mask[0]))   # far-Pacific
        self.assertTrue(bool(mask[1]))   # Western Atlantic
        self.assertFalse(bool(mask[2]))  # south of grid
        self.assertFalse(bool(mask[3]))  # north of grid

    def test_rasterize_strict_causality_and_newest_wins(self) -> None:
        cycle_dt = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
        lat, lon = 44.0, -110.0
        col, row = project_v2(np.array([lon]), np.array([lat]))
        r, c = int(row[0]), int(col[0])

        def _row(bt_val: float) -> np.ndarray:
            arr = np.full((1, 12), bt_val, dtype=np.float32)
            arr[0, 2] = lat
            arr[0, 3] = lon
            arr[0, 4] = 10.0
            return arr

        pts_list = [
            # Future availability: must be rejected
            (cycle_dt - timedelta(hours=1), cycle_dt + timedelta(minutes=5), _row(290.0)),
            # Stale (>8h old): must be rejected
            (cycle_dt - timedelta(hours=9), cycle_dt - timedelta(hours=8, minutes=30), _row(200.0)),
            # Older valid pass (5h ago)
            (cycle_dt - timedelta(hours=5), cycle_dt - timedelta(hours=4, minutes=45), _row(240.0)),
            # Newer valid pass (2h ago) -> must overwrite 240.0
            (cycle_dt - timedelta(hours=2), cycle_dt - timedelta(hours=1, minutes=45), _row(265.0)),
        ]
        out = rasterize_cycle_points(pts_list, cycle_dt)
        self.assertEqual(out.shape, (ATMS_TEMP_CHANNELS, NY_V2, NX_V2))
        self.assertEqual(out.dtype, np.uint8)
        for bi in range(7):
            self.assertAlmostEqual(float(decode_bt_u8(out[bi, r, c])), 265.0, delta=0.4)
        self.assertAlmostEqual(float(decode_age_u8(out[7, r, c])), 2.0, delta=0.05)

    def test_zero_echo_dependencies_touched(self) -> None:
        proc = subprocess.run(
            ["git", "diff", "--name-only"],
            capture_output=True,
            text=True,
            check=True,
        )
        changed = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
        dep_files = {f"pipeline/plains/{name}.py" for name in echo_scores.DEPENDENCIES}
        self.assertEqual(sorted(changed & dep_files), [])


if __name__ == "__main__":
    unittest.main()
