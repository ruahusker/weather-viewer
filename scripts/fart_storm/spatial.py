"""Development-only check of spatial discrimination at fixed site and valid hour.

A day with widespread rain can improve a pooled ranking without any location
skill. Sum concordant wet-versus-dry pairs within each radar scan and measure
the Brier gain of spatial differences against that forecast's own scan mean.
Nothing from this script enters prediction or the reserved decision.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, predict, product, recount, targets

LOG = logging.getLogger(__name__)
GROUPS = ("all", "blocked", "permitted", "weak", "wet")
BANDS = ("earlier", "late")
CUES = (*predict.ARMS, "direct", "weak", "continuation", "trend")
BINS = 1000


def cues(x: np.ndarray) -> np.ndarray:
    """Occurrence heads and secondary signals. Trend is rescaled for ranking only."""
    if x.shape != (3, 64, 64, len(predict.network.NAMES)):
        raise ValueError("Incomplete probabilities")
    a = x[1].astype(np.float32)
    fixed = a[..., 4] + a[..., 5] - a[..., 7]
    moving = a[..., 8] + a[..., 9] - a[..., 11]
    return np.concatenate(
        (
            x[..., 1].astype(np.float32),
            np.stack(
                (
                    a[..., 18],
                    a[..., 0],
                    a[..., 14],
                    0.5 + 0.5 * (0.55 * fixed + 0.45 * moving),
                )
            ),
        )
    )


def breakdown(
    truth: np.ndarray, base: np.ndarray, blocked: np.ndarray, center: tuple[int, int]
) -> np.ndarray:
    clear = np.isfinite(truth)
    wet = truth >= 20
    if np.any(blocked & (base >= 5)):
        raise ValueError("Mask inconsistent with original forecast")
    masks = np.stack(
        (
            clear,
            clear & blocked,
            clear & ~blocked & (base < 5),
            clear & (base >= 5) & (base < 20),
            clear & (base >= 20),
        ),
        axis=-1,
    )
    fields = targets.footprints(
        np.concatenate((masks, masks & wet[..., None]), axis=-1), center
    )
    area = fields.reshape(64, 64, 2, len(GROUPS)).transpose(3, 2, 0, 1)
    if not np.array_equal(area[0], area[1:].sum(axis=0)):
        raise ValueError("Incomplete classification")
    return area


def compare(area: np.ndarray, wet: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Concordance, all possible pairs, spatial variance and truth covariance.

    In each scene and subset the mean is forecast under the measurement
    support. A positive 2*covariance - variance favors the spatial forecast.
    Pair weights use true overlap, including wet and dry fractions in one box.
    """
    if (
        scores.ndim != 3
        or scores.shape[1:] != area.shape
        or area.shape != wet.shape
        or not all(np.isfinite(a).all() for a in (scores, area, wet))
        or (area > 1).any()
        or (wet < 0).any()
        or (wet > area).any()
        or scores.max() > 1
        or scores.min() < 0
    ):
        raise ValueError("Invalid area or forecast")
    out = np.zeros((len(scores), 6), dtype="d")
    ok = area > 0
    if not ok.any():
        return out
    a = area[ok].astype("d")
    w = wet[ok].astype("d")
    n = a.sum()
    z = w.sum()
    f = scores[:, ok].astype("d")
    offset = f - ((f * a).sum(axis=1) / n)[:, None]
    variance = (offset**2 * a).sum(axis=1)
    covariance = (offset * w).sum(axis=1)
    out[:, :2] = n, z
    out[:, 2:4] = np.stack((variance, covariance), axis=-1)
    if 0 < z < n:
        # Bin at 0.1 percentage points. Include half credit for ties.
        index = np.rint(BINS * f).astype("i4") + np.arange(len(f))[:, None] * (BINS + 1)

        def histogram(y: np.ndarray) -> np.ndarray:
            return np.bincount(
                index.ravel(), weights=np.tile(y, len(f)), minlength=(BINS + 1) * len(f)
            ).reshape(len(f), BINS + 1)

        hit = histogram(w)
        miss = histogram(a - w)
        out[:, 4] = (hit * (miss.cumsum(axis=1) - 0.5 * miss)).sum(axis=1)
        out[:, 5] = z * (n - z)
    return out


def summarize(a: np.ndarray) -> dict:
    result = {}
    for cue, row in zip(CUES, a, strict=True):
        count, wet, var, cov, agree, pairs = map(float, row)
        result[cue] = {
            "area": count,
            "wet": wet,
            "pairs": pairs,
            "concordance": agree / pairs if pairs else None,
            "variance": var / count if count else None,
            "covariance": cov / count if count else None,
            "gain": (2 * cov - var) / count
            if count and cue in predict.ARMS + ("direct",)
            else None,
        }
    return result


def summary(a: np.ndarray) -> dict:
    return {
        b: {g: summarize(a[i, j]) for j, g in enumerate(GROUPS)}
        for i, b in enumerate(BANDS)
    }


def run(root: Path, name: str, pin: str) -> None:
    report, info, files, arm, done = recount.bindings(root, "fit", name, pin)
    cfg = archive.read(done / "method.json", report["signature"])["registration"]
    spec, _ = product.settings(root, "fit", name, cfg["design"])
    loc, pred, method = product.risks(root, spec, info)
    if (
        report["independent"]
        or method["group"] != "fit"
        or method["arms"] != list(predict.ARMS)
    ):
        raise ValueError("Require out-of-fold forecasts")
    total = np.zeros((2, len(GROUPS), len(CUES), 6), dtype="d")
    days = {}
    scans = 0
    for issue in sorted(report["files"]):
        t = int(issue)
        f = loc / f"{issue}.npz"
        meta = archive.read(f.with_suffix(".json"), pred["files"][issue])
        if (
            digest(f) != meta["file"]
            or meta["method"] != pred["method"]
            or meta["issue"] != t
        ):
            raise ValueError("Inconsistent predictions")
        base, _, obs = recount.read(info, issue, files, arm)
        with np.load(f) as z, np.load(files[0][0] / f.name) as b:
            archive.aligned(z, info, t, pred["method"])
            dry = b["dry"]
            p, leads, centers = z["p"], z["lead"], z["at"]
        stats = np.zeros_like(total)
        for j, h in enumerate(leads):
            for k in range(3):
                truth = obs[j, k]
                if not np.isfinite(truth).any():
                    continue
                scans += 1
                q = cues(p[j, k])
                groups = breakdown(truth, base[j, k], dry[j, k], tuple(centers[j]))
                for n, (area, wet) in enumerate(groups):
                    stats[int(int(h) + k >= 36), n] += compare(area, wet, q)
        days[issue] = summary(stats)
        total += stats
        LOG.info("Checked %s, %d scans", issue, scans)
    if scans != report["count"]:
        raise ValueError("Scans missing")
    out = {
        "report": pin,
        "code": digest(Path(__file__)),
        "scans": scans,
        "bins": BINS,
        "daily": days,
        "sums": summary(total),
    }
    LOG.info("Spatial %s", freeze(done / "spatial.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--report", required=True)
    a = p.parse_args()
    run(a.root, a.name, a.report)
