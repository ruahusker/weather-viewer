"""Unit tests for 100% observation-only `goes_flow_v1` optical-flow winds & kinematics."""

from __future__ import annotations

import subprocess
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from pipeline.plains import echo_scores
from pipeline.plains.goes_flow_v1 import (
    DX_M_V2,
    DY_M_V2,
    MISS_U8,
    ZERO_U8,
    composite_side_flows,
    compute_band_flow,
    compute_vorticity_divergence,
    decode_conf_u8,
    decode_uv_u8,
    encode_conf_u8,
    encode_uv_u8,
    pack_cycle_flow_u8,
)
from pipeline.plains.neural_atmos_v2 import NX_V2, NY_V2


def _textured_field(seed: int = 7) -> np.ndarray:
    """Multi-frequency smooth synthetic brightness temperature field (215..295 K)."""
    y, x = np.meshgrid(np.arange(NY_V2, dtype=np.float64), np.arange(NX_V2, dtype=np.float64), indexing="ij")
    rng = np.random.default_rng(seed)
    field = np.full((NY_V2, NX_V2), 255.0, dtype=np.float64)
    for _ in range(18):
        kx = rng.uniform(-0.18, 0.18)
        ky = rng.uniform(-0.18, 0.18)
        if np.hypot(kx, ky) < 0.03:
            continue
        ph = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(3.0, 8.0)
        field += amp * np.sin(kx * x + ky * y + ph)
    return np.clip(field, 200.0, 315.0).astype(np.float32)


def _advect_field(field: np.ndarray, dx_px: np.ndarray | float, dy_px: np.ndarray | float) -> np.ndarray:
    """Shift `field` by `(dx_px, dy_px)` so `out[y, x] = field[y - dy, x - dx]`."""
    gy, gx = np.meshgrid(np.arange(field.shape[0], dtype=np.float64), np.arange(field.shape[1], dtype=np.float64), indexing="ij")
    return map_coordinates(field.astype(np.float64), [gy - dy_px, gx - dx_px], order=3, mode="nearest").astype(np.float32)


class TestGoesFlowV1(unittest.TestCase):
    def test_uv_quantization_roundtrip(self) -> None:
        vals = np.array([np.nan, -85.0, -25.3, 0.0, 12.7, 85.0], dtype=np.float32)
        enc = encode_uv_u8(vals)
        self.assertEqual(enc[0], MISS_U8)
        self.assertEqual(enc[3], ZERO_U8)
        dec = decode_uv_u8(enc)
        self.assertTrue(np.isnan(dec[0]))
        self.assertAlmostEqual(float(dec[3]), 0.0, places=5)
        ok = np.isfinite(vals)
        max_err = float(np.max(np.abs(dec[ok] - vals[ok])))
        self.assertLessEqual(max_err, 0.35)

        c_vals = np.array([np.nan, -0.1, 0.0, 0.25, 0.75, 1.0], dtype=np.float32)
        c_dec = decode_conf_u8(encode_conf_u8(c_vals))
        self.assertEqual(float(c_dec[0]), 0.0)
        self.assertEqual(float(c_dec[1]), 0.0)
        self.assertEqual(float(c_dec[2]), 0.0)
        self.assertAlmostEqual(float(c_dec[3]), 0.25, delta=0.01)
        self.assertAlmostEqual(float(c_dec[5]), 1.0, delta=0.01)

    def test_solid_body_translation_sign_and_speed(self) -> None:
        dt_s = 3600.0
        true_u = 20.0
        true_v = 12.0
        dx_px = true_u * dt_s / DX_M_V2
        dy_px = true_v * dt_s / DY_M_V2

        bt_prev = _textured_field(seed=11)
        bt_now = _advect_field(bt_prev, dx_px, dy_px)
        u, v, conf = compute_band_flow(bt_prev, bt_now, dt_s)

        sl = (slice(30, NY_V2 - 30), slice(30, NX_V2 - 30))
        mu = float(np.nanmean(u[sl]))
        mv = float(np.nanmean(v[sl]))
        self.assertLess(abs(mu - true_u), 1.5, msg=f"mean u={mu:.2f} vs {true_u}")
        self.assertLess(abs(mv - true_v), 1.5, msg=f"mean v={mv:.2f} vs {true_v}")
        self.assertGreater(float(np.mean(conf[sl])), 0.5)

    def test_counterclockwise_rankine_vortex_spin(self) -> None:
        dt_s = 3600.0
        cy, cx = NY_V2 / 2.0, NX_V2 / 2.0
        gy, gx = np.meshgrid(np.arange(NY_V2, dtype=np.float64), np.arange(NX_V2, dtype=np.float64), indexing="ij")
        rx = gx - cx
        ry = gy - cy
        r = np.hypot(rx, ry)
        r_core = 14.0
        # Counterclockwise rotation in (x east, y north): theta_now = theta_prev + dtheta
        dtheta = 0.45 * np.where(r <= r_core, 1.0, (r_core / np.maximum(r, 1e-6)) ** 2)
        bt_prev = _textured_field(seed=23)

        # Backward lookup: pixel at (rx, ry) came from angle -dtheta
        ct, st = np.cos(-dtheta), np.sin(-dtheta)
        src_x = cx + rx * ct - ry * st
        src_y = cy + rx * st + ry * ct
        bt_ccw = map_coordinates(bt_prev.astype(np.float64), [src_y, src_x], order=3, mode="nearest").astype(np.float32)

        u_ccw, v_ccw, _ = compute_band_flow(bt_prev, bt_ccw, dt_s)
        vort_ccw, _ = compute_vorticity_divergence(u_ccw, v_ccw)
        core = r < 8.0
        self.assertGreater(float(np.nanmean(vort_ccw[core])), 1.0e-4)

        # Reverse direction: clockwise anticyclone must give negative vorticity
        ct2, st2 = np.cos(dtheta), np.sin(dtheta)
        src_x2 = cx + rx * ct2 - ry * st2
        src_y2 = cy + rx * st2 + ry * ct2
        bt_cw = map_coordinates(bt_prev.astype(np.float64), [src_y2, src_x2], order=3, mode="nearest").astype(np.float32)

        u_cw, v_cw, _ = compute_band_flow(bt_prev, bt_cw, dt_s)
        vort_cw, _ = compute_vorticity_divergence(u_cw, v_cw)
        self.assertLess(float(np.nanmean(vort_cw[core])), -1.0e-4)

    def test_seam_free_east_west_composite(self) -> None:
        dt_s = 3600.0
        true_u = 18.0
        true_v = -10.0
        dx_px = true_u * dt_s / DX_M_V2
        dy_px = true_v * dt_s / DY_M_V2

        base_prev = _textured_field(seed=37)
        base_now = _advect_field(base_prev, dx_px, dy_px)
        # Apply a 10 K radiometric offset to East relative to West
        east_prev = base_prev + 10.0
        east_now = base_now + 10.0
        seam_col = NX_V2 // 2
        prefer_west = np.zeros((NY_V2, NX_V2), dtype=bool)
        prefer_west[:, :seam_col] = True

        u, v, c = composite_side_flows(
            east_prev, east_now, dt_s, base_prev, base_now, dt_s, prefer_west=prefer_west
        )
        band = (slice(30, NY_V2 - 30), slice(seam_col - 10, seam_col + 10))
        self.assertLess(float(np.nanmax(np.abs(u[band] - true_u))), 2.0)
        self.assertLess(float(np.nanmax(np.abs(v[band] - true_v))), 2.0)
        packed = pack_cycle_flow_u8({"08": (u, v, c), "09": (u, v, c), "10": (u, v, c), "13": (u, v, c)})
        self.assertEqual(packed.shape, (9, NY_V2, NX_V2))
        self.assertEqual(packed.dtype, np.uint8)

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
