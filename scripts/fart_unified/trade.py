"""Descriptive false-coverage curve for a sealed, rejected development forecast.

Rank only the extra 20 dBZ pixels by their issued network probability. The
eligibility cut is constant across storms and dates. No per-storm fitting,
truth-dependent cell ordering, forecast writes, or independent test access.
All rows describe the past and must never be used as independent evidence.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_storm import displacement as d
from scripts.fart_unified import compare, quality, train

LOG = logging.getLogger(__name__)
BINS = 10000
LIMITS = (0, 1, 2, 3, 4, 5)
NAMES = ("r29a", *(str(x) for x in LIMITS), "original")


def select(false_added: np.ndarray, false_removed: int, clear: int) -> np.ndarray:
    """Report the loosest whole bin that would have met each realized cap."""
    if (
        false_added.shape != (BINS + 1,)
        or np.any(false_added < 0)
        or false_removed < 0
        or clear <= 0
    ):
        raise ValueError("Coverage accounting")
    costs = np.cumsum(np.r_[0, false_added[::-1]], dtype=np.int64)
    available = false_removed + (clear * np.asarray(LIMITS, dtype=np.int64)) // 1000
    return BINS + 2 - np.searchsorted(costs, available, side="right")


def masks(a: np.ndarray, z: np.ndarray, p: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    original = a >= 20
    candidate = z >= 20
    common = original & candidate
    return np.stack(
        [original, *[common | (candidate & (p >= k)) for k in cuts], candidate]
    )


def measure(job: tuple) -> tuple:
    root, trial, group, pin, folder, t, phase, cuts = job
    cv2.setNumThreads(1)
    rec = archive.read(folder / "receipt.json", pin)
    spec = archive.read(folder / "method.json", rec["method"])
    if spec["group"] != group or spec["control"] != compare.CONTROLS[group]:
        raise ValueError("Different control")
    fc = quality.Sealed(root, trial, group, spec["probabilities"])
    s, h, probs, y, _, _ = fc.load(t)
    p = probs[:, fc.arms.index(spec["member"]), :, :, 1]
    b, _ = compare.Reference(root, group).aligned(t, s, h)
    path = folder / f"{t}.npz"
    if digest(path) != rec["files"][str(t)]:
        raise ValueError("Changed map")
    with np.load(path, allow_pickle=False) as z:
        if (
            not np.array_equal(z["site"], s)
            or not np.array_equal(z["lead"], h)
            or int(z["issue"]) != t
            or str(z["method"]) != rec["method"]
        ):
            raise ValueError("Mixed clocks")
        m = z["maps"]
    total = np.zeros((2, BINS + 1), np.int64)
    cells = np.zeros((2, 2), np.int64)
    stats = np.zeros((2, len(NAMES), 6), "d")
    for i, lead in enumerate(h):
        v = np.isfinite(y[i])
        if not v.any():
            continue
        a = int(lead >= 36)
        rank = np.floor(compare.enlarge(p[i]) * BINS).clip(0, BINS).astype(np.int32)
        wet = y[i] >= 20
        dry = v & ~wet
        old = b[i] >= 20
        new = m[i] >= 20
        if phase == 0:
            total[a] += np.bincount(rank[dry & ~old & new], minlength=BINS + 1)
            cells[a] += [np.count_nonzero(dry & old & ~new), int(dry.sum())]
        else:
            for j, field in enumerate(masks(b[i], m[i], rank, cuts[a])):
                stats[a, j] += d.counts(wet, field, v)
    return total, cells, stats


def summarize(v: np.ndarray, thresholds: np.ndarray) -> dict:
    if not np.all(v[:, :2] == v[:1, :2]) or len(v) != len(NAMES):
        raise ValueError("Different scoring areas")
    n, y, p, h, c, e = v.T
    clear = n - y
    false = p - h
    result = {}
    for i, key in enumerate(NAMES):
        dh = int(h[i] - h[0])
        df = int(false[i] - false[0])
        result[key] = {
            "p20_cut": None
            if key in ("r29a", "original")
            else int(thresholds[i - 1]) / BINS,
            "fss33": float(c[i] / e[i]),
            "hits": int(h[i]),
            "false": int(false[i]),
            "hit_delta": dh,
            "false_delta": df,
            "added_false_per_1000": float(1000 * df / clear[i]),
            "false_per_1000": float(1000 * false[i] / clear[i]),
            "far": float(false[i] / p[i]),
            "detection": float(h[i] / y[i]),
            "csi": float(h[i] / (y[i] + false[i])),
            "marginal_false_per_hit": float(
                (false[i] - false[i - 1]) / (h[i] - h[i - 1])
            )
            if i > 1 and h[i] > h[i - 1]
            else None,
        }
        if key not in ("r29a", "original") and df * 1000 > clear[i] * int(key):
            raise ValueError("Inconsistent cap")
    return result


def run(
    root: Path,
    trial: str,
    group: str,
    experiment: str,
    pin: str,
    report_pin: str,
    workers: int,
) -> None:
    if group not in compare.CONTROLS or not 1 <= workers <= 8:
        raise ValueError("Development only")
    folder = train.folder(root, trial) / group / experiment
    if experiment not in ("tendency-observed-3-trend",):
        raise ValueError("Restricted to the preliminary comparison")
    rec = archive.read(folder / "receipt.json", pin)
    previous = archive.read(folder / "report.json", report_pin)
    check = archive.read(folder / "verification/method.json", previous["signature"])
    if check["maps"] != pin:
        raise ValueError("Wrong forecast")
    args = [
        (root, trial, group, pin, folder, t) for t in sorted(map(int, rec["files"]))
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        totals, cells, _ = map(
            np.stack,
            zip(*pool.map(measure, [(*j, 0, None) for j in args]), strict=True),
        )
        cuts = np.stack(
            [
                select(hist, int(removed), int(clear))
                for hist, (removed, clear) in zip(
                    totals.sum(0), cells.sum(0), strict=True
                )
            ]
        )
        stats = np.stack(
            [r[2] for r in pool.map(measure, [(*j, 1, cuts) for j in args])]
        )
    output = {
        "group": group,
        "forecast": pin,
        "comparison": report_pin,
        "source": digest(Path(__file__)),
        "note": "Retrospective descriptive curve, using a different pooled cutoff in each lead group. Never deploy.",
    }
    for name, v, indices in zip(("earlier", "late"), stats.sum(0), cuts, strict=True):
        result = summarize(v, indices)
        original = previous[name]["thresholds"]["20"]
        for j, k in enumerate(("r29a", "original")):
            if (
                original["counts"]["hit"][j] != result[k]["hits"]
                or original["counts"]["false"][j] != result[k]["false"]
                or abs(
                    original["fss33"][("reference", "candidate")[j]]
                    - result[k]["fss33"]
                )
                > 1.0e-8
            ):
                raise ValueError("Endpoints disagree with registered comparison")
        output[name] = result
    LOG.info("Diagnostic %s", freeze(folder / "false-curve.json", output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument("--pin", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--experiment", default="tendency-observed-3-trend")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.root, a.trial, a.group, a.experiment, a.pin, a.report, a.workers)
