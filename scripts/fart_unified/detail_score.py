"""Independent stop-year check of the two-hour forecast history comparison.

Use only late 2024 following a 72 hour gap. Conditioning on an actual hit is a
verification diagnostic. The inference function receives forecasts and time
alone. Average joint probabilities before inferring any conditional rates.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as ld
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import detail_fit as fit
from scripts.fart_unified import detail_model as net
from scripts.fart_unified import region_fit

LOG = logging.getLogger(__name__)
METHODS = (*net.ARMS, "reversed")
SUBSETS = (
    "endpoint",
    "previous2",
    "prior_hit2",
    "survival2",
    "new2",
    "previous1",
    "prior_hit1",
    "survival1",
    "new1",
)
SCORES = ("brier", "auc", "mean")
WIDTHS = (11, 33)
BINS = 1024


def models(root: Path, pin: str, device: str = fit.DEVICE) -> dict:
    folder = fit.folder(root)
    spec = archive.read(folder / "receipt.json", pin)
    sig = spec["method"]
    if archive.read(folder / "method.json", sig) != fit.policy():
        raise ValueError("Unregistered comparison")
    return {
        arm: [
            fit.restore(folder, k, sig, spec["models"][k]).to(
                device, memory_format=torch.channels_last
            )
            for k in [fit.key(arm, s) for s in fit.SEEDS]
        ]
        for arm in net.ARMS
    }


@torch.inference_mode()
def predict(ensemble: dict, x: torch.Tensor, when: torch.Tensor) -> np.ndarray:
    """Return P(now), P(earlier), and P(both) in lag order 2, 1."""
    results = []
    for method in METHODS:
        a = x.flip(1) if method == "reversed" else x
        arm = "detail" if method == "reversed" else method
        members = ensemble[arm]
        if len(members) != len(fit.SEEDS):
            raise ValueError("Missing seed")
        probs = [torch.cat(net.marginals(model(a, when)), 1) for model in members]
        results.append(torch.stack(probs).mean(0))
    return torch.stack(results, 1).cpu().numpy()


def discrimination(p: np.ndarray, yes: np.ndarray) -> np.ndarray:
    """AUC numerator and denominator within a single site, issue and valid hour."""
    if (
        p.ndim != 2
        or yes.dtype != bool
        or p.shape[1:] != yes.shape
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Need valid paired probabilities")
    n = int(yes.sum())
    pairs = n * (len(yes) - n)
    terms = np.zeros((len(p), 2), "d")
    if pairs:
        classes = np.minimum((p * BINS).astype("i4"), BINS - 1)
        for j, z in enumerate(classes):
            clear = np.bincount(z[~yes], minlength=BINS)
            wet = np.bincount(z[yes], minlength=BINS)
            terms[j] = np.dot(wet, clear.cumsum() - 0.5 * clear), pairs
    return terms


def components(p: np.ndarray, wet: np.ndarray, ok: np.ndarray) -> np.ndarray:
    yes = wet[ok]
    q = p[:, ok]
    out = np.zeros((len(q), 6), "d")
    out[:, 0] = len(yes)
    out[:, 1] = yes.sum()
    out[:, 2] = q.sum(1, dtype="d")
    out[:, 3] = np.square(q - yes).sum(1, dtype="d")
    out[:, 4:] = discrimination(q, yes)
    return out


def spatial(p: np.ndarray, wet: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Soft FSS terms computed with matched neighborhoods and missing pixels excluded."""
    if (
        p.shape != (len(METHODS), 128, 128)
        or known.shape != p.shape[1:]
        or wet.shape != known.shape
        or known.dtype != bool
        or wet.dtype != bool
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Unpaired grids")
    inputs = np.concatenate(
        (
            known[..., None],
            (known & wet)[..., None],
            np.moveaxis(p, 0, -1) * known[..., None],
        ),
        -1,
    ).astype("f")
    terms = []
    for w in WIDTHS:
        a = cv2.boxFilter(
            inputs, cv2.CV_32F, (w, w), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        k = known & (a[..., 0] >= 0.9 * w * w)
        f = a[k, 1:] / a[k, :1]
        z = f[:, 0:1].astype("d")
        r = f[:, 1:].astype("d")
        terms.append(np.stack([(2 * z * r).sum(0), (z * z + r * r).sum(0)], -1))
    return np.stack(terms)


def terms(x: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple:
    if (
        x.shape != (2, 128, 128)
        or x.dtype != np.uint8
        or y.shape != (3, 128, 128)
        or y.dtype != np.uint8
        or (y > 2).any()
        or p.shape != (len(METHODS), 5, 128, 128)
        or not np.all((p >= 0) & (p <= 1))
        or (p[:, 3:] > p[:, :1] + 1e-6).any()
        or (p[:, 3:] > p[:, 1:3] + 1e-6).any()
        or (p[:, :1] + p[:, 1:3] - p[:, 3:] > 1 + 1e-6).any()
        or np.any((x[:, None] == 255) & (y[None] > 0))
    ):
        raise ValueError("Invalid states or probabilities")
    end = y[2] == 2
    known = y[2] > 0
    now = p[:, 0]
    data = [components(now, end, known)]
    for k in range(2):
        old = p[:, 1 + k]
        both = p[:, 3 + k]
        measured = y[k] > 0
        echo = y[k] == 2
        predicted = (x[k] >= 80) & (x[k] != 255)
        confirmed = echo & predicted
        new = (y[k] == 1) & ~predicted
        data.extend(
            (
                components(old, echo, measured),
                components(old, echo, measured & predicted),
                components(
                    (both / old.clip(min=1e-8)).clip(0, 1), end, known & confirmed
                ),
                components(
                    ((now - both) / (1 - old).clip(min=1e-8)).clip(0, 1),
                    end,
                    known & new,
                ),
            )
        )
    return np.stack(data), spatial(now, end, known)


def differences(values: np.ndarray) -> dict:
    return {
        "coarse_to_detail": ld.paired(values[:, [0, 1]]),
        "reverse_to_detail": ld.paired(values[:, [2, 1]]),
    }


def describe(points: np.ndarray, space: np.ndarray, dates: np.ndarray) -> dict:
    if (
        points.shape != (len(dates), len(SUBSETS), len(METHODS), 6)
        or space.shape != (len(dates), len(WIDTHS), len(METHODS), 2)
        or not np.array_equal(
            points[:, :, :, :2], np.repeat(points[:, :, :1, :2], len(METHODS), 2)
        )
        or np.any(points[..., 5] != points[:, :, 0:1, 5])
    ):
        raise ValueError("Scored different pixels")
    g, b = surface_scores.records(dates, draws=8000)
    summary = {"frames": len(dates), "weeks": b.shape[1]}
    for j, key in enumerate(SUBSETS):
        count, yes, p, err, numerator, denominator = np.moveaxis(
            ld.combine(points[:, j], g, b), -1, 0
        )
        rates = (
            metrics.ratio(err, count),
            metrics.ratio(numerator, denominator),
            metrics.ratio(p, count),
        )
        summary[key] = {
            "count": int(count[0, 0]),
            "wet": int(yes[0, 0]),
            "informative": int(np.count_nonzero(points[:, j, 0, 5])),
            **{name: differences(r) for name, r in zip(SCORES, rates, strict=True)},
        }
    for j, w in enumerate(WIDTHS):
        cross, energy = np.moveaxis(ld.combine(space[:, j], g, b), -1, 0)
        summary["soft" + str(w * 3)] = differences(metrics.ratio(cross, energy))
    return summary


def run(root: Path, pin: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    d = fit.Data.read(root)
    use = d.split[2]
    if (
        len(use) != 1747
        or d.issue[use].min() < region_fit.CHANGE + 72
        or (
            (d.issue[use] + d.lead[use]).astype("datetime64[h]").astype("datetime64[Y]")
            != np.datetime64("2024")
        ).any()
    ):
        raise ValueError("Later 2024 only")
    ensemble = models(root, pin)
    point = []
    space = []
    for j in range(0, len(use), 32):
        ids = use[j : j + 32]
        x, t, _ = d.batch(ids)
        probabilities = predict(ensemble, x, t)
        for k, p in zip(ids, probabilities, strict=True):
            a, b = terms(d.x[k].numpy(), d.y[k].numpy(), p)
            point.append(a)
            space.append(b)
        if not j % 320:
            LOG.info("Independent later 2024 %s/%s", j + len(ids), len(use))
    clock = d.issue[use] + d.lead[use]
    late = d.lead[use] >= 36
    result = {
        "code": digest(Path(__file__)),
        "fit": pin,
        "inputs": fit.PIN,
        "methods": list(METHODS),
        "bins": BINS,
    }
    for key, include in (("earlier", ~late), ("late", late)):
        result[key] = describe(
            np.stack(point)[include], np.stack(space)[include], clock[include]
        )
    LOG.info(
        "Native validation %s", freeze(fit.folder(root) / "validation.json", result)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    a = parser.parse_args()
    run(a.root, a.pin)
