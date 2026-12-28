"""Native forecast history experiment. Radar is a label only."""

import unittest

import numpy as np
import torch

from scripts.fart_unified import detail_archive as samples
from scripts.fart_unified import detail_fit as fit
from scripts.fart_unified import detail_model as net
from scripts.fart_unified import detail_score as score


class TestNativeForecastHistory(unittest.TestCase):
    def setUp(self) -> None:
        self.t = np.array([470000, 470100])
        self.h = np.array([20, 58])
        self.s = np.array(["XXX", "LNX"])
        self.x = np.zeros((2, 2, 128, 128), "u1")
        self.y = np.ones((2, 3, 128, 128), "u1")

    def test_only_known_forecasts_and_calendar(self) -> None:
        self.x[:, :, 5, :] = 255
        self.y[:, :, 5, :] = 0
        samples.validate(self.t, self.h, self.s, self.x, self.y)
        self.x[0, 1, 5, 7] = 0
        with self.assertRaises(ValueError):
            samples.validate(self.t, self.h, self.s, self.x, self.y)
        self.x[0, 1, 5, 7] = 255
        self.y[0, 1, 5, 7] = 1
        with self.assertRaises(ValueError):
            samples.validate(self.t, self.h, self.s, self.x, self.y)
        self.y[0, 1, 5, 7] = 0
        with self.assertRaises(ValueError):
            samples.validate(np.array([490000, 490030]), self.h, self.s, self.x, self.y)
        with self.assertRaises(ValueError):
            samples.validate(self.t, self.h * 0 + 14, self.s, self.x, self.y)
        with self.assertRaises(ValueError):
            samples.validate(self.t, self.h, self.s, self.x[:, :1], self.y)
        with self.assertRaises(ValueError):
            samples.schedule({470000: [("XXX", 34)]})

    def test_invalid_vs_clear_and_exact_quarter_dbz(self) -> None:
        a = torch.tensor(self.x).float()
        a[0, :, 0:4, 0:4] = 255
        a[0, 0, 4:8, 4:8] = 79
        a[1, 0, 4:8, 4:8] = 80
        t = torch.tensor(net.clock(self.t, self.h))
        z = net.features(a, t, "coarse")
        self.assertEqual(z.shape, (2, net.N, 32, 32))
        self.assertEqual(z[0, : net.SUMMARY, 0, 0].sum().item(), 0)
        self.assertEqual(z[1, 0, 0, 0].item(), 1)
        self.assertEqual(z[0, 5, 1, 1].item(), 0)
        self.assertEqual(z[1, 5, 1, 1].item(), 1)
        self.assertEqual(z[:, -net.SUBPIXELS :].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            net.features(a[:, :1], t, "coarse")

    def test_permuted_pixels_share_summary_only(self) -> None:
        a = torch.tensor(self.x).float()
        a[0, 0, 4, 4] = 96
        a[1, 0, 6, 7] = 96
        t = torch.tensor(net.clock(self.t, self.h)[:1]).expand(2, -1)
        pooled = net.features(a, t, "coarse")
        fine = net.features(a, t, "detail")
        self.assertTrue(torch.equal(pooled[0], pooled[1]))
        self.assertTrue(torch.equal(fine[:, :, :1, :1], pooled[:, :, :1, :1]))
        self.assertTrue(
            torch.equal(fine[:, : -net.SUBPIXELS], pooled[:, : -net.SUBPIXELS])
        )
        self.assertFalse(torch.equal(fine[0], fine[1]))
        residual = fine[:, -net.SUBPIXELS :].reshape(2, 4, 16, 32, 32)
        torch.testing.assert_close(
            residual.sum(2), torch.zeros(2, 4, 32, 32), atol=1e-6, rtol=0
        )

    def test_lead_and_fractional_year(self) -> None:
        launch = (
            np.array(["2024-01-01T00", "2024-07-02T00"], dtype="datetime64[h]").astype(
                "i8"
            )
            - 24
        )
        t = net.clock(launch, np.array([24, 24]))
        np.testing.assert_allclose(
            t[:, :4], [[-0.2, 1, 0, 1], [-0.2, 1, 0, -1]], atol=1e-5
        )
        with self.assertRaises(ValueError):
            net.clock(self.t, np.array([14, 60]))

    def test_probabilities_and_missing_pairs(self) -> None:
        z = torch.zeros((1, net.OUTPUTS, 2, 2), requires_grad=True)
        cur, earlier, both = net.marginals(z)
        self.assertTrue(
            (cur == 0.5).all() and (earlier == 0.5).all() and (both == 0.25).all()
        )
        y = torch.ones((1, 3, 2, 2))
        y[:, :, 0, 1] = 0
        y[:, 0] = 0
        y[:, 1, 1, 1] = 2
        y[:, 2, 1, 1] = 2
        score = net.objective(z, y)
        self.assertAlmostEqual(score.item(), 1.5 * np.log(2), places=5)
        score.backward()
        self.assertEqual(z.grad[:, :, 0, 1].count_nonzero().item(), 0)
        self.assertEqual(z.grad[:, [1, 3]].count_nonzero().item(), 0)
        self.assertLess(z.grad[0, 4, 1, 1].item(), 0)
        self.assertGreater(z.grad[0, 2, 0, 0].item(), 0)
        self.assertEqual(net.objective(z, y * 0).item(), 0)
        row = fit.statistics(z.detach(), y)
        np.testing.assert_equal(row[0, :, 0].numpy(), [3, 0, 3, 0, 3])

    def test_same_initialization_and_learnable(self) -> None:
        scores = []
        for arm in net.ARMS:
            torch.manual_seed(9)
            model = net.Joint(arm)
            clock = torch.tensor(net.clock(self.t, self.h))
            z = model(torch.tensor(self.x).float(), clock)
            scores.append(z.detach())
            counts = fit.statistics(z.detach(), torch.tensor(self.y))
            self.assertTrue(
                np.isfinite(fit.summarize(counts.numpy(), self.h)["selection"])
            )
            loss = net.objective(z, torch.tensor(self.y))
            loss.backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())
            self.assertGreater(float(model.head.weight.grad.abs().sum()), 0)
        torch.testing.assert_close(*scores)


class TestNativeHistoryEvaluation(unittest.TestCase):
    def test_rank_and_ties(self) -> None:
        terms = score.discrimination(
            np.array([[1.0, 0], [0.5, 0.5], [0, 1.0]]), np.array([True, False])
        )
        np.testing.assert_equal(terms, [[1, 1], [0.5, 1], [0, 1]])
        self.assertEqual(
            score.discrimination(np.zeros((3, 0)), np.array([], bool)).sum(), 0
        )

    def test_measurement_conditioning_occurs_in_scoring_only(self) -> None:
        x = np.zeros((2, 128, 128), "u1")
        x[:, 0, 0:3] = 80
        y = np.ones((3, 128, 128), "u1")
        y[0, 0, 0:2] = 2
        y[1, 0, 0:3] = 0
        y[2, 0, 0] = 2
        probs = np.full((3, 5, 128, 128), 0.5, "f")
        probs[:, 3:] = 0.125
        counts, fss = score.terms(x, y, probs)
        np.testing.assert_equal(
            counts[score.SUBSETS.index("prior_hit2"), 0, :2], [3, 2]
        )
        np.testing.assert_equal(
            counts[score.SUBSETS.index("survival2"), 0, :3], [2, 1, 0.5]
        )
        self.assertEqual(counts[score.SUBSETS.index("survival1")].sum(), 0)
        result = score.describe(counts[None], fss[None], np.array([475000]))
        self.assertEqual(result["endpoint"]["brier"]["coarse_to_detail"]["change"], 0)
        self.assertIsNone(result["survival1"]["brier"]["coarse_to_detail"]["reference"])
        probs[0, 3:] = 0.6
        with self.assertRaises(ValueError):
            score.terms(x, y, probs)

    def test_neighborhood_score_masks_missing_cells(self) -> None:
        wet = np.zeros((128, 128), bool)
        wet[10:80] = True
        ok = np.ones_like(wet)
        ok[:20] = False
        p = np.stack([wet, wet, ~wet]).astype("f")
        p[1, :20] = 1.0 - p[1, :20]
        a = score.spatial(p, wet, ok)
        np.testing.assert_equal(a[:, 0], a[:, 1])
        np.testing.assert_allclose(a[:, 0, 0], a[:, 0, 1])
        self.assertTrue((a[:, 2, 0] < a[:, 2, 1]).all())

    def test_predict_only_uses_prior_pair_and_averages_members(self) -> None:
        class Simple(torch.nn.Module):
            def forward(self, x: torch.Tensor, when: torch.Tensor) -> torch.Tensor:
                return x[:, :1].expand(-1, 5, -1, -1)

        x = torch.zeros((2, 2, 128, 128))
        x[:, 1] = 8
        p = score.predict(
            {k: [Simple() for _ in fit.SEEDS] for k in net.ARMS}, x, torch.zeros((2, 5))
        )
        self.assertEqual(p.shape, (2, 3, 5, 128, 128))
        np.testing.assert_equal(p[:, 0], p[:, 1])
        self.assertTrue((p[:, 2, 0] > 0.99).all())
        np.testing.assert_allclose(p[:, 0, 0], 0.5)
