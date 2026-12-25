"""Tests verifying pure-NumPy QPFStudentNumPy matches PyTorch QPFStudentNet exactly."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.distill_qpf_fast import QPFStudentNet, QPFStudentNumPy, save_student_npz
from pipeline.plains.qpf_dist import DEFAULT_FEATURES, DEFAULT_PRIORS, THRESHOLDS, exceedance_probs


class TestQPFFastStudent(unittest.TestCase):
    def test_numpy_matches_pytorch_exactly(self) -> None:
        torch.manual_seed(17)
        net = QPFStudentNet(DEFAULT_FEATURES, DEFAULT_PRIORS, h1=80, h2=48).eval()
        rng = np.random.default_rng(21)
        x = rng.normal(size=(64, DEFAULT_FEATURES)).astype(np.float32)
        prior = rng.uniform(0.0, 2.0, size=(64, DEFAULT_PRIORS)).astype(np.float32)

        with torch.inference_mode():
            lg, rt = net(torch.from_numpy(x), torch.from_numpy(prior))
            p_exc_pt = exceedance_probs(lg).numpy()
            rt_pt = rt.numpy()

        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "qpf_student.npz"
            save_student_npz(net, npz)
            student = QPFStudentNumPy.load(npz)
            p_exc_np, rt_np = student.predict_dist(x, prior)
            amt = student.predict(x, prior, soft_lo=0.06, soft_hi=0.12, scale_factor=1.60)

        self.assertEqual(p_exc_np.shape, (64, len(THRESHOLDS)))
        np.testing.assert_allclose(p_exc_np, p_exc_pt, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(rt_np, rt_pt, atol=1e-5, rtol=1e-5)
        self.assertTrue(np.isfinite(p_exc_np).all() and np.isfinite(rt_np).all())
        self.assertTrue(np.all(np.diff(p_exc_np, axis=1) <= 1e-6))
        self.assertTrue(np.all((amt >= 0.0) & (amt <= 8.0)))


if __name__ == "__main__":
    unittest.main()
