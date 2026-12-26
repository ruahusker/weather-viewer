"""Unit tests for warm-started 100% obs-only MSLPPlainsNet (`mslp_v1`/`mslp_v2`)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains import companions
from pipeline.plains.conditions import MSLPCompanion
from pipeline.plains.mslp_specialist import (
    ARCTIC_RAOB_DIM,
    ARCTIC_SURF_DIM,
    KNOT_LEADS,
    MSLPPlainsNet,
    build_arctic_features,
    eval_clim,
    fit_alt_calibration,
    fit_mslp_normals,
)
from pipeline.plains.network import Batch
from pipeline.plains.observations import LEVELS, SURFACE, UPPER
from pipeline.plains.records import LAGS, N_COEF, UPPER_LAGS
from pipeline.plains.training import build


class MSLPPlainsNetTests(unittest.TestCase):
    def test_fit_normals_and_alt_calibration_float64(self) -> None:
        rng = np.random.default_rng(7)
        n_h, n_s = 24 * 400, 6
        coords = np.array([
            [-100.0, 40.0, 300.0],
            [-95.0, 41.0, 250.0],
            [-90.0, 42.0, 200.0],
            [-85.0, 40.0, 250.0],
            [-105.0, 45.0, 900.0],
            [-92.0, 38.0, 200.0],
        ], dtype=np.float32)
        s_hr = 400000
        hrs = np.arange(s_hr, s_hr + n_h, dtype=np.int64)
        a_rad = (hrs / (24.0 * 365.2425)) * (2.0 * np.pi)
        true_mslp = (15.0 + 4.0 * np.cos(a_rad)[:, None] + rng.normal(0.0, 0.5, (n_h, n_s))).astype(np.float16)
        true_mslp[:, 5] = np.nan
        normals = fit_mslp_normals(true_mslp, s_hr, coords, min_obs=1000)
        self.assertEqual(normals.shape, (n_s, N_COEF))
        self.assertTrue(np.isfinite(normals).all())
        p_jan = eval_clim(normals, np.array([s_hr]))
        self.assertAlmostEqual(float(p_jan[0, 5]), float(p_jan[0, 1]), delta=0.5)

        t_f = rng.uniform(20.0, 90.0, (n_h, n_s)).astype(np.float32)
        alt = true_mslp.astype(np.float32) - 1.2 - 0.6 * ((t_f - 55.0) / 30.0)
        a_c, b_c = fit_alt_calibration(true_mslp.astype(np.float32), alt, t_f, min_obs=500)
        self.assertAlmostEqual(float(a_c[0]), 1.2, delta=0.1)
        self.assertAlmostEqual(float(b_c[0]), 0.6, delta=0.1)
        self.assertEqual(float(a_c[5]), 0.0)

    def test_arctic_features_shape_and_finiteness(self) -> None:
        rng = np.random.default_rng(3)
        a_surf = rng.normal(1015.0, 8.0, (2, 4, 5, 6)).astype(np.float32)
        a_surf[0, 0, 0, 0] = np.nan  # fallback to alt
        a_raob = rng.normal(5400.0, 100.0, (2, 2, 3, 2, 3)).astype(np.float32)
        asx, arx = build_arctic_features(a_surf, a_raob)
        self.assertEqual(asx.shape, (2, 5, ARCTIC_SURF_DIM))
        self.assertEqual(arx.shape, (2, 3, ARCTIC_RAOB_DIM))
        self.assertTrue(np.isfinite(asx).all())
        self.assertTrue(np.isfinite(arx).all())
        self.assertEqual(float(asx[0, 0, 1]), 1.0)  # altimeter rescued!

    def test_companion_manifest_includes_normals(self) -> None:
        self.assertEqual(
            set(companions.EXTRA_FILES["mslp_v1"]),
            {"member-1.pt", "member-2.pt", "member-3.pt", "nqg.pt", "normals.npy", "mslp_normals.npy", "alt_cal.npz", "blend.json"},
        )
        self.assertTrue(hasattr(MSLPCompanion, "apply"))


if __name__ == "__main__":
    unittest.main()
