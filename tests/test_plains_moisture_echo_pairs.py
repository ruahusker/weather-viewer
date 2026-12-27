"""Regression checks for the isolated 2025 radar pair experiment."""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest(
        "Use the FART training environment for PyTorch tests"
    ) from exc

from scripts.fart_moisture import echo_fit
from scripts.fart_moisture import echo_objective as loss
from scripts.fart_moisture import echo_response as model
from scripts.fart_moisture import echo_training as data
from scripts.fart_moisture import echo_validate as check


class Echo(unittest.TestCase):
    def test_cutoffs_and_missing(self) -> None:
        obs = np.full((128, 128), np.nan)
        obs[12, 13:21] = [4.99, 5.0, 19.99, 20.0, 34.99, 35.0, 44.99, 45.0]
        actual = data.labels(obs)
        np.testing.assert_array_equal(actual[0, :9], [-1, 0, 1, 1, 2, 2, 3, 3, 4])
        self.assertEqual((actual >= 0).sum(), 8)
        obs[117, 45] = 0
        with self.assertRaises(ValueError):
            data.labels(obs)
        with self.assertRaises(ValueError):
            data.labels(np.full_like(obs, np.nan))

    def test_quantized_thresholds_and_strong_echoes(self) -> None:
        old = np.array(
            [0.0, 4.999, 5.0, 19.999, 20.0, 34.999, 35.0, 44.999, 45.0, 73.2], dtype="f"
        )
        fields = SimpleNamespace(
            **{
                k: np.zeros_like(old)
                for k in ("small", "medium", "broad", "band", "sharp", "forcing")
            }
        )
        pixels = data.quantize(fields, old)
        self.assertEqual(pixels.dtype, np.int8)
        for level in (5, 20, 35, 45):
            np.testing.assert_array_equal(pixels[:, 4] >= level * 2, old >= level)
        for trial in (-200.0, 200.0):
            fixed = check.transform(np.full_like(old, trial), old, 1.0)
            np.testing.assert_array_equal(fixed >= 35, old >= 35)
            np.testing.assert_array_equal(fixed[old >= 35], old[old >= 35])
        fields.sharp[1] = np.nan
        with self.assertRaises(ValueError):
            data.quantize(fields, old)

    def test_column_mask_and_context(self) -> None:
        mask = np.array([True, False, True])
        x = np.broadcast_to(model.ORIGIN, (3, len(data.COLUMNS))).copy()
        x[0, 37] = 1e7
        x[1, 11] = 1.0
        y = model.standardize(x, mask)
        np.testing.assert_array_equal(y[1:], 0.0)
        self.assertEqual(y[0, 37], 3.0)
        for context, count in zip(model.TAGS, (15, 31, 38)):
            self.assertEqual(np.sum(model.active(context)), count)
        x[1, 0] = -0.0001
        with self.assertRaises(ValueError):
            model.standardize(x, mask)
        with self.assertRaises(ValueError):
            echo_fit.Settings("lifetime", "weather")

    def test_gradients_and_no_radar_outside_support(self) -> None:
        net = model.Response("flow", 10)
        x = torch.zeros((2, 25, 25, len(data.COLUMNS)))
        mask = torch.ones(x.shape[:-1])
        pixels = torch.zeros((2, 105, 105, len(data.FINE)))
        target = torch.full((2, 105, 105), -1.0)
        target[:, 12:93, 12:93] = 0
        target[0, 25:78, 22:52] = 2
        target[1, 25:78, 42:72] = 2
        y = net(x, mask, pixels)
        y.retain_grad()
        cost, terms = loss.score(y, target, 1.5, loss.VARIANTS["lifetime"])
        cost.backward()
        self.assertTrue(torch.isfinite(terms).all())
        self.assertGreater(y.grad.abs().sum().item(), 0.0)
        self.assertEqual(y.grad[target < 0].abs().sum().item(), 0.0)
        for w in net.parameters():
            self.assertTrue(torch.isfinite(w.grad).all())
        with self.assertRaises(ValueError):
            loss.score(y[:1], target[:1], 1.5, loss.VARIANTS["lifetime"])
        with self.assertRaises(ValueError):
            net(x, mask, pixels[:1])

    def test_motion_is_verifiable_separately_from_area(self) -> None:
        truth = np.zeros((2, 55, 55), "f")
        truth[0, 10:35, 8:25] = 21
        truth[1, 10:35, 23:40] = 21
        truth[0, :2] = np.nan
        correct = np.nan_to_num(truth)
        frozen = np.stack([correct[0], correct[0]])
        v = check.measures(truth, np.stack([correct, frozen], axis=1))
        self.assertTrue((v["transition"][0, :, 2] > 0).all())
        np.testing.assert_array_equal(v["transition"][1, :, 2], 0)
        np.testing.assert_array_equal(v["scores"][:, 1, 2], 425)
        self.assertEqual(v["scores"][0, 1, 3], 425)
        self.assertLess(v["scores"][1, 1, 3], 425)
        self.assertEqual(v["scores"][0, 1, 0], 53 * 55)
        event = torch.as_tensor(correct[None] >= 20, dtype=torch.float32)
        held = torch.as_tensor(frozen[None] >= 20, dtype=torch.float32)
        ok = torch.as_tensor(np.isfinite(truth[None]), dtype=torch.float32)
        self.assertAlmostEqual(loss.dynamics(event, event, ok)[0].item(), 1.0)
        self.assertEqual(loss.dynamics(held, event, ok)[0].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
