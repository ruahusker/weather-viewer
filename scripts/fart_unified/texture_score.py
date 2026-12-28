"""Separate weather-supported echo placement from the effect of reversing texture.

Both forecasts are sealed before radar is opened. Summaries retain raw matched
counts and sample complete launch weeks, including hours where both signs miss.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics
from scripts.fart_unified import antithetic, arrays, quality, risk_maps, transfer

LOG = logging.getLogger(__name__)
NAMES = ("neither", "original_only", "reverse_only", "both")


def record(
    a: np.ndarray, b: np.ndarray, y: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Counts arranged by forecast membership, followed by 33 km FSS terms."""
    if (
        a.ndim != 2
        or not a.shape == b.shape == y.shape == valid.shape
        or valid.dtype != bool
        or np.isinf(y).any()
    ):
        raise ValueError("Misaligned sample")
    ok = np.isfinite(y) & valid
    if not ok.any() or not np.isfinite(a[ok]).all() or not np.isfinite(b[ok]).all():
        raise ValueError("Missing weather or radar")
    f = (a >= 20) & ok
    g = (b >= 20) & ok
    t = (y >= 20) & ok
    z = 1 * f + 2 * g
    counts = np.bincount(z[ok], minlength=4)
    hits = np.bincount(z[t], minlength=4)
    k = metrics.box(ok, 11)
    keep = ok & (k >= 0.9 * 121)
    first, second, truth = [
        metrics.box(m, 11)[keep].astype("d") / k[keep] for m in (f, g, t)
    ]

    def terms(p: np.ndarray, q: np.ndarray) -> tuple:
        return 2 * (p * q).sum(), (p * p + q * q).sum()

    return np.array(
        [
            *counts,
            *hits,
            *terms(first, truth),
            *terms(second, truth),
            *terms(first, second),
        ],
        "d",
    )


def summary(days: np.ndarray, rows: np.ndarray) -> dict:
    v = quality.boot(days // 168, rows)
    n = v[:, :4]
    y = v[:, 4:8]

    def interval(x: np.ndarray) -> list:
        keep = x[1:][np.isfinite(x[1:])]
        if not np.isfinite(x[0]) or len(keep) == 0:
            return [None, None, None]
        return np.round(np.r_[x[0], np.quantile(keep, [0.025, 0.975])], 8).tolist()

    def rate(a: np.ndarray, b: np.ndarray) -> list:
        return interval(metrics.ratio(a, b))

    prec = metrics.ratio(y, n)
    fss = metrics.ratio(v[:, 8::2], v[:, 9::2])
    out = {}
    for j, name in enumerate(NAMES):
        out[name] = {
            "points": int(n[0, j]),
            "hits": int(y[0, j]),
            "confirmation": interval(prec[:, j]),
        }
    return {
        "cases": len(days),
        "weeks": len(np.unique(days // 168)),
        "groups": out,
        "fraction_of_original_still_wet": rate(n[:, 3], n[:, 1] + n[:, 3]),
        "confirmed_difference_vs_original_only": interval(prec[:, 3] - prec[:, 1]),
        "missed_by_both": rate(y[:, 0], y.sum(1)),
        "recovered_original_misses": rate(y[:, 2], y[:, 0] + y[:, 2]),
        "original_fss": interval(fss[:, 0]),
        "reverse_fss": interval(fss[:, 1]),
        "fss_change": interval(fss[:, 1] - fss[:, 0]),
        "agreement33": interval(fss[:, 2]),
    }


def evaluate(root: Path, group: str, pin: str) -> None:
    home, rec = antithetic.lock(root, group, pin)
    control = transfer.Fixed(root, group, risk_maps.PARENTS[group])
    if set(map(int, rec["files"])) != set(control.issues):
        raise ValueError("Missing inversion")
    labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    if rec["files"].keys() != labels["files"].keys():
        raise ValueError("Wrong outcome list")
    index = []
    stats = {"base": [], "fixed": []}
    for t in control.issues:
        s, h, b, m, mask = control.get(t)
        _, y = arrays.read_file(
            root / "unified" / group / "outcomes", labels, t, "y", (s, h)
        )
        which = np.flatnonzero((np.isfinite(y) & mask).any((1, 2)))
        index.extend((t, h[i]) for i in which)
        for name, old in (("base", b), ("fixed", m)):
            _, rev = arrays.read_file(home, rec, t, name, (s, h))
            stats[name].extend(record(old[i], rev[i], y[i], mask[i]) for i in which)
    days, leads = np.array(index).T
    results = {}
    for label, use in (("13-35", leads < 36), ("36-60", leads >= 36)):
        results[label] = {
            name: summary(days[use], np.stack(rows)[use])
            for name, rows in stats.items()
        }
    LOG.info(
        "Attribution %s %s",
        group,
        freeze(
            home / "attribution.json",
            {
                "group": group,
                "pin": pin,
                "source": digest(Path(__file__)),
                "parent": risk_maps.PARENTS[group],
                "outcomes": arrays.OUTCOMES[group],
                "draws": quality.DRAWS,
                "bands": results,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit"))
    p.add_argument("pin")
    a = p.parse_args()
    evaluate(a.root, a.group, a.pin)
