"""Training device, gradient, and portable checkpoint regression checks."""

from __future__ import annotations

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_TORCH = find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Use the isolated forecast environment")
class TrainingTests(unittest.TestCase):
    def test_interval_training_matches_smoothed_quantile_gradient(self) -> None:
        import numpy as np
        import torch
        from scipy.special import expit

        from pipeline.plains.accelerator import training_device
        from pipeline.plains.ranges import SHAPES, layers
        from pipeline.plains.train_ranges import interval_loss

        rng = np.random.default_rng(512)
        arrays = [rng.normal(size=s, scale=0.08).astype(np.float32) for s in SHAPES]
        x = rng.normal(size=(128, 58)).astype(np.float32)
        truth = rng.normal(size=(128, 6)).astype(np.float32)
        z, h, q = layers(arrays, x)
        factor = np.exp(1.1 * z)
        dz = (expit(22 * (factor - truth)) - 0.9) * 1.1 * factor * (1 - z**2) / len(x)
        dq = (dz @ arrays[4].T) * (1 - q**2)
        dh = (dq @ arrays[2].T) * (1 - h**2)
        expected = (x.T @ dh, dh.sum(0), h.T @ dq, dq.sum(0), q.T @ dz, dz.sum(0))
        device = training_device()
        params = [torch.tensor(v, device=device, requires_grad=True) for v in arrays]
        loss = interval_loss(params, torch.tensor(x, device=device), torch.tensor(truth, device=device))
        loss.backward()
        for parameter, gradient in zip(params, expected, strict=True):
            np.testing.assert_allclose(parameter.grad.cpu().numpy(), gradient, rtol=1e-4, atol=1e-6)

    def test_explicit_device_and_no_silent_fallback(self) -> None:
        from pipeline.plains import accelerator as acc

        with patch.dict(os.environ, {"WX_PLAINS_TRAIN_DEVICE": "mps"}):
            self.assertEqual(acc.training_device("cpu").type, "cpu")
            with (
                patch.object(acc.torch.backends.mps, "is_available", return_value=False),
                self.assertRaises(RuntimeError),
            ):
                acc.training_device()
            with (
                patch.object(acc.torch.backends.mps, "is_available", return_value=True),
                patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}),
                self.assertRaises(RuntimeError),
            ):
                acc.training_device()
        with self.assertRaises(ValueError):
            acc.training_device("unknown")

    def test_thermal_backoff_ends_only_when_cool(self) -> None:
        from pipeline.plains import accelerator as acc

        states = iter([3, 2, 1, 0, 3, 0, 0, 1, 0])
        with (
            patch.object(acc, "thermal_reader", return_value=lambda: next(states)),
            patch.object(acc.time, "sleep") as sleep,
            self.assertLogs(acc.LOG, level="INFO"),
        ):
            acc.thermal_backoff(2.0)
            acc.thermal_backoff(2.0)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [10] * 7 + [2.5])

    def test_portable_preserves_nested_optimizer_state(self) -> None:
        import torch

        from pipeline.plains.accelerator import portable

        src = torch.ones(3, requires_grad=True)
        saved = portable({"state": {0: {"average": src * 2}}, "rng": ([src], 13)})
        self.assertIsInstance(saved["rng"], tuple)
        self.assertEqual(saved["rng"][1], 13)
        for tensor in (saved["state"][0]["average"], saved["rng"][0][0]):
            self.assertFalse(tensor.requires_grad)
            self.assertEqual(tensor.device.type, "cpu")
        torch.testing.assert_close(saved["state"][0]["average"], torch.full((3,), 2.0))

    @unittest.skipUnless(find_spec("cv2"), "Requires the radar training environment")
    def test_radar_samples_and_motion_gradients(self) -> None:
        import torch
        from torch.nn import functional as F

        from pipeline.plains.train_tracking import sample_echo

        gen = torch.Generator().manual_seed(273)
        src = torch.rand(2, 1, 8, 16, dtype=torch.float64, generator=gen) * 60
        pos = torch.rand(2, 14, 21, 2, dtype=src.dtype, generator=gen)
        pos = pos * torch.tensor([20.0, 12.0]) - 2
        edges = [[-1, 0], [-0.5, 2], [15.5, 7.5], [15, 7], [16, 8], [0, 0], [1, -0.125], [22, 21]]
        pos[:, 0, : len(edges)] = torch.tensor(edges)
        pos.requires_grad_()
        grid = (pos + 0.5) * src.new_tensor([2 / 16, 2 / 8]) - 1
        baseline = F.grid_sample(src, grid, mode="bilinear", align_corners=False)
        expected = torch.autograd.grad(baseline.square().mean(), pos)[0]
        for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
            with self.subTest(device=device):
                dtype = torch.float32 if device == "mps" else src.dtype
                sample = pos.detach().to(device=device, dtype=dtype).requires_grad_()
                proposed = sample_echo(src.to(device=device, dtype=dtype), sample)
                grad = torch.autograd.grad(proposed.square().mean(), sample)[0]
                tol = 1.0e-4 if device == "mps" else 1.0e-11
                torch.testing.assert_close(proposed.cpu().double(), baseline, rtol=tol, atol=tol)
                torch.testing.assert_close(grad.cpu().double(), expected, rtol=tol, atol=tol)


if __name__ == "__main__":
    unittest.main()
