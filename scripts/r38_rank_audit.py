"""Locate where equal-area placement is lost on the development calendar.

This diagnostic receives no model comparators, does not fit weights, and
never writes forecasts. Restrict pixels to causal issue files and simultaneous
observed coverage. Future radar is used only by the equal-area scoring function.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.r38_distribution import GROUPS, sample
from scripts.r38_verify import box, equal_area
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def predictors(p: np.ndarray, e: np.ndarray) -> dict:
    """Location cues, independent of probability calibration and wet area."""
    a, b, c, d = np.moveaxis(p, 2, 0)

    def logit(x: np.ndarray) -> np.ndarray:
        return np.log((x + 1e-6) / (1.000001 - x))

    m = logit(b)
    high = logit(c)
    avg = box(b, 11) / 121
    heavy = box(c, 11) / 121
    expected = 5 * a + 15 * b + 15 * c + 10 * d
    relative = m - logit(box(b, 29) / 841)
    severe = logit(d) - logit(box(d, 29) / 841)
    return {
        "tied": np.zeros_like(b),
        "p5": a,
        "p20": b,
        "p35": c,
        "p45": d,
        "expected": expected,
        "avg20": avg,
        "avg35": heavy,
        "traced": e,
        "p20+contrast": m + 0.65 * e,
        "p35+contrast": high + 0.65 * e,
        "broad": m + logit(avg),
        "mixture": m + high,
        "relative": relative,
        "relativeTail": severe,
        "core": logit(d) + relative + 0.65 * e,
        "residual": high + relative + 0.65 * e,
        "obs20": m + 1.4 * e,
        "obs45": logit(d) + 1.4 * e,
        "joint": m + relative + 1.4 * e,
        "jointTail": high + severe + 1.4 * e,
        "conditional": c / b.clip(1e-6),
    }


def audit(root: Path, name: str) -> dict:
    folder = root / "probability" / name
    totals = {}
    n = 0
    for path in sorted(folder.glob("2025??????.npz")):
        with np.load(path) as f, np.load(root / "truth" / path.name) as t:
            if (
                int(t["issue"]) != issue_hour(path.stem)
                or int(f["issue"]) != int(t["issue"])
                or not np.array_equal(f["start"][1], t["times"][0])
            ):
                raise ValueError("Inconsistent launch data")
            y = t["dbz"][1:]
            ceiling = t["ceiling"][1:, :, None, None]
            pred = predictors(f["prob"].astype("f"), f["evidence"].astype("f") / 40)
        for i, k in enumerate((20, 35, 45)):
            valid = sample(y, ceiling, k)
            wet = valid & (y >= k)
            if not wet.any():
                continue
            norm = box(valid, 11)
            weight = ((norm >= 30.25) & valid) / norm.clip(1)
            frac = box(wet, 11) * weight
            for label, value in pred.items():
                src = totals.setdefault(label, np.zeros((3, 3, 2)))
                num, den = equal_area(value, valid, wet, weight, frac)
                for j, g in enumerate(GROUPS):
                    src[j, i] += [num[g].sum(), den[g].sum()]
        n += 1
        if n % 20 == 0:
            LOG.info("Processed %d", n)
    results = {
        k: (v[..., 0] / v[..., 1].clip(1e-8)).round(6).tolist()
        for k, v in totals.items()
    }
    return {"launches": n, "location": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    cv2.setNumThreads(1)
    scores = audit(opt.root, opt.name)
    out = opt.root / "scores" / opt.name
    out.mkdir(exist_ok=True, parents=True)
    (out / "location-2025.json").write_text(json.dumps(scores, indent=2))
    for name, a in scores["location"].items():
        LOG.info("%s F04–12 %s", name, a[1])


if __name__ == "__main__":
    main()
