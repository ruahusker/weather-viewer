"""Unit tests for two-stage 100% obs-only `ReflFlow-v4` reflectivity model."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from pipeline.plains import echo_scores
from pipeline.plains.goes_flow_v1 import DX_M_V2, DY_M_V2, encode_uv_u8
from pipeline.plains.neural_atmos_v2 import NX_V2, NY_V2
from pipeline.plains.refl_flow_v4 import (
    ADVECT_LEADS_V4,
    COND_V4_CH,
    GOES_FLOW_CTX_CH,
    SYN_EXTRA_CH,
    ReflDetailNetV4,
    ReflFlowV4Companion,
    SynopticReflRolloutV4,
    decode_goes_flow_ctx,
    semi_lagrangian_advect,
)
from pipeline.plains.refl_gen import TILE
from pipeline.plains.refl_gen_v2 import COND_V2_CH, ReflSharpNetV2


class TestReflFlowV4(unittest.TestCase):
    def test_pairing_requires_cgroup_and_host_headroom(self) -> None:
        from pipeline.plains.refl_flow_v4 import tile_workers

        with tempfile.TemporaryDirectory() as folder, patch("torch.get_num_threads", return_value=1):
            root = Path(folder)
            mem = root / "meminfo"
            self.assertEqual(tile_workers(2, root, mem), 1)
            (root / "memory.high").write_text(str(14 << 30))
            (root / "memory.stat").write_text(f"anon {10 << 30}\nshmem 0\nkernel 2000\nfile {7 << 30}\n")
            mem.write_text(f"MemAvailable: {7 << 20} kB\n")
            self.assertEqual(tile_workers(2, root, mem), 2)
            self.assertEqual(tile_workers(1, root, mem), 1)
            mem.write_text(f"MemAvailable: {5 << 20} kB\n")
            self.assertEqual(tile_workers(2, root, mem), 1)
            mem.write_text(f"MemAvailable: {7 << 20} kB\n")
            (root / "memory.stat").write_text(f"anon {10 << 30}\nshmem {2 << 30}\nkernel 2000\n")
            self.assertEqual(tile_workers(2, root, mem), 1)
            (root / "memory.high").write_text("max")
            self.assertEqual(tile_workers(2, root, mem), 1)

    def test_pairing_preserves_batch_shape_order_and_joins(self) -> None:
        from pipeline.plains.refl_flow_v4 import run_conus_tiles_v4

        class Observed:
            def eval(self):
                return self

            def sample(self, cond, scalar, z0, noise_scale, support):
                return 0.35 + z0 * 0.12 + 0.07 * z0.mean(0, keepdim=True)

        rng = np.random.default_rng(543)
        data = np.zeros((COND_V4_CH, 87, 145), np.float32)
        data[5:7] = 0.8
        noise = rng.standard_normal(data.shape[1:], dtype=np.float32)
        args = (Observed(), data, np.zeros(8, "f"), noise)
        region = np.zeros(data.shape[1:], bool)
        region[10:70, 20:100] = True
        with patch("torch.get_num_threads", return_value=1):
            for size, mask in [(4, None), (3, region), (12, region & False)]:
                opts = {"tile": 40, "halo": 4, "stride": 26, "batch_size": size, "region": mask}
                serial, stats = run_conus_tiles_v4(*args, **opts)
                paired, other = run_conus_tiles_v4(*args, batch_workers=2, **opts)
                self.assertEqual(stats, other)
                self.assertEqual(serial.tobytes(), paired.tobytes())
            self.assertFalse(any(t.name.startswith("echo_") for t in threading.enumerate()))
            with self.assertRaises(ValueError):
                run_conus_tiles_v4(*args, batch_workers=3)
            with self.assertRaises(ValueError):
                run_conus_tiles_v4(*args, batch_workers=2, device="cuda")
        with patch("torch.get_num_threads", return_value=4), self.assertRaises(ValueError):
            run_conus_tiles_v4(*args, batch_workers=2)

    def test_operational_pressure_matches_training_channel(self) -> None:
        """Exercise the public inference path up to the actual tile-network input."""
        from pipeline.plains import refl_flow_v4 as flow

        comp = ReflFlowV4Companion.__new__(ReflFlowV4Companion)
        comp.height = comp.width = 16
        comp.my = np.zeros(4, dtype=int)
        comp.mx = np.arange(4)
        comp.i700 = 0
        comp._f00_adv_dbz = np.zeros((16, 16), np.float32)
        comp._syn_r_traj = None
        comp.noise = Mock()
        comp.model = None
        comp.rho = comp.noise_scale = 0.0
        comp.tile, comp.halo, comp.stride, comp.batch_size = 16, 0, 16, 1
        comp.stats = {}
        weather = np.zeros((4, 14), np.float32)
        weather[:, 6] = [-6, 13.25, 27, np.nan]
        upper = np.zeros((4, 1, 4), np.float32)
        blank = np.full((16, 16), flow.CLEAR_DBZ, np.float32)
        with patch.object(flow, "run_conus_tiles_v4", return_value=(blank, flow.TileRunV4Stats())) as tiles:
            comp.apply(5, 499663, weather, upper, atmos_phys_vec={})
        pressure = tiles.call_args.args[1][12]
        np.testing.assert_allclose(pressure[0, :5], [-1.925, 0, 1.375, 0, 0], atol=1e-6)
        self.assertEqual(weather[0, 6], -6)

    def test_semi_lagrangian_advection_translation_and_rotation(self) -> None:
        ny, nx = 96, 128
        yy, xx = torch.meshgrid(torch.arange(ny, dtype=torch.float32), torch.arange(nx, dtype=torch.float32), indexing="ij")
        x0, y0 = 40.0, 40.0
        blob = torch.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * 4.0 ** 2)).unsqueeze(0).unsqueeze(0)
        u_ms = torch.full((1, 1, ny, nx), 20.0)
        v_ms = torch.full((1, 1, ny, nx), 10.0)
        dt_s = 10800.0
        out = semi_lagrangian_advect(blob, u_ms, v_ms, dt_s=dt_s, dx_m=DX_M_V2, dy_m=DY_M_V2)[0, 0]
        flat_idx = int(torch.argmax(out).item())
        py, px = divmod(flat_idx, nx)
        exp_x = x0 + 20.0 * dt_s / DX_M_V2
        exp_y = y0 + 10.0 * dt_s / DY_M_V2
        self.assertLess(abs(px - exp_x), 0.51, msg=f"px={px} vs exp={exp_x:.2f}")
        self.assertLess(abs(py - exp_y), 0.51, msg=f"py={py} vs exp={exp_y:.2f}")

        # Counterclockwise Rankine vortex rotates a horizontal bar counterclockwise (angle > 0)
        cy, cx = ny / 2.0, nx / 2.0
        rx, ry = xx - cx, yy - cy
        r = torch.hypot(rx, ry).clamp_min(1.0)
        bar = (torch.exp(-(ry ** 2) / 6.0) * torch.exp(-(rx ** 2) / 220.0)).unsqueeze(0).unsqueeze(0)
        vt = 12.0 * torch.where(r <= 12.0, r / 12.0, 12.0 / r)
        u_rot = (-vt * ry / r).unsqueeze(0).unsqueeze(0)
        v_rot = (vt * rx / r).unsqueeze(0).unsqueeze(0)
        bar_rot = semi_lagrangian_advect(bar, u_rot, v_rot, dt_s=7200.0)[0, 0]
        # Moment <rx * ry> becomes positive for CCW rotation of a horizontal bar
        mom = float((bar_rot * rx * ry).sum().item())
        self.assertGreater(mom, 0.0)

    def test_decode_goes_flow_ctx_vorticity_sign(self) -> None:
        ny, nx = NY_V2, NX_V2
        yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
        rx, ry = xx - nx / 2.0, yy - ny / 2.0
        r = np.hypot(rx, ry)
        r_safe = np.maximum(r, 1.0)
        vt = 20.0 * np.where(r <= 15.0, r / 15.0, 15.0 / r_safe)
        u = -vt * ry / r_safe
        v = vt * rx / r_safe

        pkt = np.zeros((1, 9, ny, nx), dtype=np.uint8)
        for bi in range(4):
            pkt[0, 2 * bi] = encode_uv_u8(u)
            pkt[0, 2 * bi + 1] = encode_uv_u8(v)
        pkt[0, 8] = 200
        ctx = decode_goes_flow_ctx(pkt)
        self.assertEqual(ctx.shape, (1, GOES_FLOW_CTX_CH, ny, nx))
        self.assertTrue(torch.isfinite(ctx).all().item())
        core = r < 8.0
        self.assertGreater(float(ctx[0, 2][core].mean().item()), 0.5)

        zero_ctx = decode_goes_flow_ctx(np.zeros((1, 9, ny, nx), dtype=np.uint8))
        self.assertEqual(float(zero_ctx.abs().max().item()), 0.0)

    def test_synoptic_rollout_shapes_finiteness_and_cpu_speed(self) -> None:
        torch.set_num_threads(1)
        model = SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16).eval()
        r0 = torch.rand(1, 1, NY_V2, NX_V2) * 0.4
        m0 = torch.ones(1, 1, NY_V2, NX_V2)
        drv = torch.randn(1, len(ADVECT_LEADS_V4), 18, NY_V2, NX_V2) * 0.2
        gf = torch.randn(1, GOES_FLOW_CTX_CH, NY_V2, NX_V2) * 0.2
        ih = torch.tensor([12], dtype=torch.long)

        t0 = time.monotonic()
        with torch.inference_mode():
            out = model(r0, m0, drv, gf, ih)
        dt = time.monotonic() - t0
        self.assertEqual(out["r_syn"].shape, (1, len(ADVECT_LEADS_V4) - 1, 1, NY_V2, NX_V2))
        self.assertTrue(torch.isfinite(out["r_syn"]).all().item())
        self.assertTrue(torch.isfinite(out["p20_logit"]).all().item())
        self.assertTrue(torch.isfinite(out["p35_logit"]).all().item())
        self.assertGreaterEqual(float(out["r_syn"].min().item()), 0.0)
        self.assertLessEqual(float(out["r_syn"].max().item()), 1.0)
        print(f"SynopticReflRolloutV4 1-thread CPU F00->F60 rollout: {dt:.3f}s")
        self.assertLess(dt, 15.0)

    def test_detail_v4_warm_start_exact_v2_parity(self) -> None:
        v2 = ReflSharpNetV2().eval()
        v4 = ReflDetailNetV4(padding_mode="zeros").eval()
        v4.warm_start_from_v2(v2.state_dict())
        cond2 = torch.rand(2, COND_V2_CH, TILE, TILE) * 0.5
        cond4 = torch.cat((cond2, torch.rand(2, SYN_EXTRA_CH, TILE, TILE)), dim=1)
        self.assertEqual(cond4.shape[1], COND_V4_CH)
        sc = torch.rand(2, 8)
        z0 = torch.randn(2, 1, TILE, TILE)
        with torch.inference_mode():
            diff = float((v4.sample(cond4, sc, z0=z0) - v2.sample(cond2, sc, z0=z0)).abs().max().item())
        self.assertLess(diff, 1.0e-5)

    def test_no_waffle_seam_on_tiled_field(self) -> None:
        from pipeline.plains.refl_flow_v4 import run_conus_tiles_v4

        torch.manual_seed(123)
        v4 = ReflDetailNetV4(padding_mode="replicate").eval()
        for p in v4.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
        h, w = 384, 384
        cond = np.zeros((COND_V4_CH, h, w), dtype=np.float32)
        cond[5] = 0.7
        cond[6] = 0.4
        cond[14] = 0.7
        cond[COND_V2_CH:] = 0.45
        sc = np.array([0.1, 0.0, 1.0, 0.0, 1.0, 0.1, 0.0, 0.0], dtype=np.float32)
        z0 = np.zeros((h, w), dtype=np.float32)
        out, stats = run_conus_tiles_v4(v4, cond, sc, z0, tile=160, halo=16, stride=96, batch_size=4)
        self.assertGreater(stats.active_tiles, 4)
        # Interior away from outer domain edge must be perfectly flat (zero waffle seam)
        interior = out[32:-32, 32:-32]
        max_seam_diff = float(interior.max() - interior.min())
        self.assertLess(max_seam_diff, 0.01, msg=f"Detected tile waffle seam spread: {max_seam_diff:.4f} dBZ")

    def test_decode_refl_norm_mask_parity(self) -> None:
        from pipeline.plains.neural_atmos_v3 import REFL_DBZ_MIN, REFL_DBZ_STEP
        from pipeline.plains.refl_gen import DBZ_SCALE
        from pipeline.plains.train_refl_flow_v4 import _decode_refl_norm_mask

        u8 = np.zeros((1, 2, 2, 4), dtype=np.uint8)
        u8[0, 1] = 255  # valid radar mask everywhere
        u8[0, 0, 0, :] = [0, 1, 56, 110]
        u8[0, 1, 1, 0] = 0  # invalid mask
        u8[0, 0, 1, 0] = 110
        r_norm, mask = _decode_refl_norm_mask(u8)
        self.assertEqual(float(r_norm[0, 0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(r_norm[0, 0, 0, 1]), 5.0 / DBZ_SCALE, places=5)
        for col, code in ((2, 56), (3, 110)):
            exp_dbz = REFL_DBZ_MIN + (code - 1.0) * REFL_DBZ_STEP
            self.assertAlmostEqual(float(r_norm[0, 0, 0, col]), exp_dbz / DBZ_SCALE, places=5)
        self.assertGreaterEqual(float(r_norm[0, 0, 0, 2]) * DBZ_SCALE, 20.0)
        self.assertGreaterEqual(float(r_norm[0, 0, 0, 3]) * DBZ_SCALE, 35.0)
        self.assertEqual(float(mask[0, 0, 1, 0]), 0.0)
        self.assertEqual(float(r_norm[0, 0, 1, 0]), 0.0)

    def test_release_check_and_live_companion_smoke(self) -> None:
        import json
        import shutil
        import tempfile
        from pathlib import Path

        from pipeline.plains import companions
        from pipeline.plains.neural_atmos_v2 import NX_V2, NY_V2, NeuralAtmosV2Grid
        from pipeline.plains.refl_flow_v4 import ReflFlowV4Companion

        rel = Path("data/plains/conus/releases/fart-refl-flow-v4")
        v2a = Path("data/plains/conus/releases/fart-conus-v2a")
        if not (rel / "manifest.json").is_file() or not (v2a / "manifest.json").is_file():
            self.skipTest("fart-refl-flow-v4 release not present")
        sha = companions.digest(rel / "manifest.json")
        info, rep = companions.check(rel, "refl_flow_v4", v2a, sha, 500000)
        self.assertEqual(info["kind"], "refl_flow_v4")
        self.assertTrue(rep["approved"])
        self.assertTrue(all(rep["gate_checks"].values()))

        # Fail-closed check: tampered config.json must raise ValueError
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "fart-refl-flow-v4"
            shutil.copytree(rel, bad)
            cfg = json.loads((bad / "config.json").read_text())
            cfg["noise_scale"] = 0.77
            (bad / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                companions.check(bad, "refl_flow_v4", v2a, sha, 500000)

        # 1-thread CPU rollout timing + companion instantiation check
        torch.set_num_threads(1)
        comp = ReflFlowV4Companion(rel, info, rep, seed=500000)
        na_grid = NeuralAtmosV2Grid()
        drv = np.zeros((len(ADVECT_LEADS_V4), 18, NY_V2, NX_V2), dtype=np.float16)
        f00 = np.zeros((2, NY_V2, NX_V2), dtype=np.uint8)
        gf = np.zeros((9, NY_V2, NX_V2), dtype=np.uint8)
        stats = comp.run_synoptic_from_driver(drv, f00, gf, 500000, na_grid)
        print(f"ReflFlowV4Companion 1-thread CPU synoptic rollout: {stats}")
        self.assertLess(stats["elapsed_s"], 10.0)
        self.assertIsNotNone(comp._syn_r_traj)

    def test_zero_echo_dependencies_touched(self) -> None:
        proc = subprocess.run(["git", "diff", "--name-only"], capture_output=True, text=True, check=True)
        changed = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
        dep_files = {f"pipeline/plains/{name}.py" for name in echo_scores.DEPENDENCIES}
        self.assertEqual(sorted(changed & dep_files), [])
        self.assertNotIn("pipeline/plains/refl_gen_v2.py", changed)


if __name__ == "__main__":
    unittest.main()
