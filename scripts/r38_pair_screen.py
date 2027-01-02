"""A development-only agreement test for paired r38 heads, never other models.

Summarize a small set of fixed masking and intensity choices. The full
r38_verify script is still required for an actual decision. All forecasts
must be recomputed on their native lattice with the deployment decoder.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import pacific_consensus as pair
from scripts.r38_verify import box
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def check(root: Path, first: str, second: str) -> list[Path]:
    if Path(first).name != first or Path(second).name != second:
        raise ValueError("Expected internal paired runs")
    a, b = (root / "fixed" / name for name in (first, second))
    x, y = (json.loads((p / "run.json").read_text()) for p in (a, b))
    for field in (
        "decoder",
        "spectral",
        "rain_motion",
        "steering",
        "gradient",
        "hashes",
        "marine",
        "renewal",
        "wave",
        "balanced",
    ):
        if not x.get(field) or x[field] != y[field]:
            raise ValueError("Different underlying forecast")
    if (
        not x.get("lifecycle")
        or x.get("innovation")
        or not y.get("innovation")
        or not y.get("lifecycle")
    ):
        raise ValueError("Expected lifetime and innovation from r38 only")
    left = sorted(a.glob("2025??????.npz"))
    if not left or {p.name for p in left} != {p.name for p in b.glob("2025??????.npz")}:
        raise ValueError("Unequal issue lists")
    return left


def data(root: Path, a: Path, second: str) -> tuple:
    issue = issue_hour(a.stem)
    with (
        np.load(a) as m,
        np.load(root / "fixed" / second / a.name) as n,
        np.load(root / "truth" / a.name) as t,
    ):
        if (
            not a.stem.startswith("2025")
            or int(t["issue"]) != issue
            or any(
                int(f["issue"]) != issue or not np.array_equal(f["t0"], t["times"][0])
                for f in (m, n)
            )
        ):
            raise ValueError("Unequal clocks")
        return (
            m["dbz"].astype("f") / 100,
            n["dbz"].astype("f") / 100,
            t["dbz"][1:],
            t["ceiling"][1:, :, None, None],
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--modes", choices=pair.OPTIONS, nargs="+", default=pair.OPTIONS)
    o = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    items = check(o.root, o.first, o.second)
    names = [o.first, o.second, *o.modes]
    scores = np.zeros((len(names), 4, 18, 7), dtype="d")
    for i, f in enumerate(items):
        a, b, y, cap = data(o.root, f, o.second)
        fields = [a, b] + [pair.fuse(a, b, m) for m in o.modes]
        for j, k in enumerate([5, 20, 35, 45]):
            valid = y > -100
            if k >= 35:
                valid &= ~((cap < k) & (y >= cap))
            wet = valid & (y >= k)
            clear = valid & (y < 5)
            count = box(valid, 11)
            w = np.where(count >= 30.25, 1 / np.maximum(count, 1), 0) * valid
            q = box(wet, 11) * w
            for z, v in enumerate(fields):
                pred = (v >= k) & valid
                s = box(pred, 11) * w
                for m, t in enumerate(
                    [
                        wet,
                        clear,
                        pred,
                        pred & wet,
                        pred & clear,
                        2 * s * q,
                        s * s + q * q,
                    ]
                ):
                    scores[z, j, :, m] += t.sum((1, 2, 3), dtype="d")
        if i % 20 == 0:
            LOG.info("Scored %d of %d", i + 1, len(items))
    for tag, ix in [
        ("middle", slice(3, 12)),
        ("total", slice(18)),
        ("late", slice(12, 18)),
    ]:
        for n, x in zip(names, scores, strict=True):
            wet, clear, fcst, hits, false, cross, den = x[:, ix].sum(1).T
            LOG.info(
                "%s %s FSS %s POD20 %.4f FAR20 %.4f false5/20 %s",
                tag,
                n,
                (cross / np.maximum(den, 1e-5)).round(5),
                hits[1] / wet[1],
                1 - hits[1] / fcst[1],
                (1000 * false / clear)[:2].round(3),
            )


if __name__ == "__main__":
    main()
