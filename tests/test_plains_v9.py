"""Unit tests for Wave 3 PlainsNet-v9 (47-ch NeuralAtmos-v3 + 10.5 km Nest)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import arctic, echo_scores
from pipeline.plains.archive import catalog
from pipeline.plains.neural_atmos_nest import NEST_STATIC_CH, NEST_SENSOR_CH, NeuralAtmosNestCore, NeuralAtmosNestGrid
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.neural_atmos_v3 import NeuralAtmosV3Core
from pipeline.plains.network import batch
from pipeline.plains.plains_v9 import (
    NA_V4_NEST_CHANNELS,
    NA_V4_SCALE,
    PlainsNetV9,
    load_v9_checkpoint,
    rollout_na_v4_nest_knots,
    save_v9_checkpoint,
)
from pipeline.plains.records import Window, coordinates
from pipeline.plains.training import build


class TestPlainsV9(unittest.TestCase):
    def test_echo_scores_dependencies_untouched(self) -> None:
        ch = set(subprocess.check_output(["git", "diff", "--name-only"]).decode().splitlines())
        deps = {f"pipeline/plains/{d}.py" for d in echo_scores.DEPENDENCIES}
        self.assertEqual(sorted(ch & deps), [])

    def test_scale_and_rollout_mask(self) -> None:
        self.assertEqual(len(NA_V4_SCALE), NA_V4_NEST_CHANNELS)
        self.assertEqual(NA_V4_NEST_CHANNELS, 47)

        og = NeuralAtmosV2Grid(nx=32, ny=24, dx_m=42000.0, dy_m=42000.0)
        ng = NeuralAtmosNestGrid(nx=48, ny=32, dx_m=10500.0, dy_m=10500.0)
        na3 = NeuralAtmosV3Core(grid=og, widths=(16, 24, 32, 48, 64)).eval()
        nest = NeuralAtmosNestCore(grid=ng, outer_grid=og, widths=(16, 24, 32, 48)).eval()

        def _fake_cfg(n_pts: int, ny: int, nx: int) -> dict[str, torch.Tensor]:
            return {
                "x0": torch.zeros(n_pts, dtype=torch.long),
                "y0": torch.zeros(n_pts, dtype=torch.long),
                "x1": torch.ones(n_pts, dtype=torch.long),
                "y1": torch.ones(n_pts, dtype=torch.long),
                "w00": torch.full((n_pts,), 0.25, dtype=torch.float32),
                "w10": torch.full((n_pts,), 0.25, dtype=torch.float32),
                "w01": torch.full((n_pts,), 0.25, dtype=torch.float32),
                "w11": torch.full((n_pts,), 0.25, dtype=torch.float32),
            }

        s_mask = np.array([True, False, True, False], dtype=bool)
        r_mask = np.array([True, False], dtype=bool)
        s0_o = torch.zeros((1, 27, og.ny, og.nx), dtype=torch.float32)
        ctx_o = torch.zeros((1, 30, og.ny, og.nx), dtype=torch.float32)
        d0_n = torch.ones((1, 16, ng.ny, ng.nx), dtype=torch.float32) * 0.5
        ctx_n = torch.zeros((1, NEST_STATIC_CH + NEST_SENSOR_CH, ng.ny, ng.nx), dtype=torch.float32)
        ih = torch.tensor([12], dtype=torch.long)

        sk, rk = rollout_na_v4_nest_knots(
            na3, nest,
            _fake_cfg(4, og.ny, og.nx), _fake_cfg(2, og.ny, og.nx),
            _fake_cfg(4, ng.ny, ng.nx), _fake_cfg(2, ng.ny, ng.nx),
            s_mask, r_mask,
            s0_o, ctx_o, d0_n, ctx_n, ih, (0, 3, 6), short_1h_until=3,
        )
        self.assertEqual(sk.shape, (1, 3, 4, 47))
        self.assertEqual(rk.shape, (1, 3, 2, 47))
        self.assertTrue(torch.isfinite(sk).all() and torch.isfinite(rk).all())
        self.assertEqual(float(sk[:, :, ~s_mask, 30:].abs().max().item()), 0.0)
        self.assertEqual(float(rk[:, :, ~r_mask, 30:].abs().max().item()), 0.0)

    def test_plains_v9_forward_and_checkpoint_roundtrip(self) -> None:
        from pipeline.plains import buoys
        from pipeline.plains.observations import LEVELS, SURFACE, UPPER
        from pipeline.plains.plains_v9 import KNOT_LEADS_V9

        sites = catalog()
        coords = coordinates(sites["surface"])
        radios = coordinates(sites["balloons"])
        a_meta = arctic.load_stations()
        as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
        ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
        n_s, n_r = len(coords), len(radios)
        normals = np.zeros((n_s, 2, 19), dtype=np.float32)
        mslp_normals = np.zeros((n_s, 19), dtype=np.float32)
        alt_a = np.ones(n_s, dtype=np.float32)
        alt_b = np.zeros(n_s, dtype=np.float32)

        base = build(normals, depth=2, dropout=0.0, upstream=True, adaptive=True, evolve=True)
        model = PlainsNetV9(base, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, buoy_dropout=0.0, na_dropout=0.0, raob_drop=0.0, full_arctic_drop=0.0).eval()
        bsz, n_l, n_q = 2, 3, 16
        leads = np.broadcast_to(np.array([3, 6, 12], dtype=np.int64)[None], (bsz, n_l))
        win = Window(
            hours=np.array([100, 106], dtype=np.int64),
            surface=np.zeros((bsz, 7, n_s, len(SURFACE)), dtype=np.float32),
            upper=np.zeros((bsz, 3, n_r, len(LEVELS), len(UPPER)), dtype=np.float32),
        )
        bat = batch(win, leads)
        bseq = torch.zeros((bsz, len(buoys.LAGS), len(buoys.STATIONS), 5), dtype=torch.float32)
        q = torch.arange(n_q, dtype=torch.long)
        sk = torch.randn((bsz, len(KNOT_LEADS_V9), n_q, 47), dtype=torch.float32) * 0.2
        rk = torch.randn((bsz, len(KNOT_LEADS_V9), n_r, 47), dtype=torch.float32) * 0.2

        with torch.inference_mode():
            f1, a1 = model(bat, bseq, q, sk, rk)
        self.assertEqual(f1.shape, (2, 3, 16, 18))
        self.assertTrue(torch.isfinite(f1).all() and torch.isfinite(a1).all())

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v9.pt"
            save_v9_checkpoint(model, ck, {"depth": 2, "dropout": 0.0, "upstream": True, "adaptive": True, "evolve": True})
            m2, _ = load_v9_checkpoint(ck, normals, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords)
            with torch.inference_mode():
                f2, a2 = m2(bat, bseq, q, sk, rk)
        self.assertTrue(torch.allclose(f1, f2, atol=1e-5))
        self.assertTrue(torch.allclose(a1, a2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
