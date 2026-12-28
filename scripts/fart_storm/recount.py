"""Independently recompute storm counts from the maps, after the sealed comparison.

No imports from the network, the generator, the paired scoring routines, or
OpenCV. The 33 km windows use integer summed-area tables and float64 fractions.
Include every missing, clear and incomplete triplet in the inventory checks.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases

LOG = logging.getLogger(__name__)
ORDER = ("reference", "candidate")
KEYS = ("measured", "observed_echo", "predicted_echo", "hit", "miss", "false")
FLOW = ("stale", "retained", "new", "false_start")


def windows(x: np.ndarray) -> np.ndarray:
    """11 by 11 squares at 3 km, zero outside the sampled domain."""
    if x.ndim != 2 or x.dtype != bool:
        raise ValueError("Expected a two dimensional mask")
    a = np.pad(x, ((6, 5), (6, 5))).cumsum(0, dtype="i4").cumsum(1, dtype="i4")
    return a[11:, 11:] + a[:-11, :-11] - a[11:, :-11] - a[:-11, 11:]


def frame(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Measured, event, forecast, hit, twice cross product and total energy."""
    if x.shape != (2, *y.shape) or not np.isfinite(x).all() or np.isinf(y).any():
        raise ValueError("Invalid forecast or observation")
    ok = np.isfinite(y)
    truth = ok & (y >= 20)
    support = windows(ok)
    centers = ok & (support >= 109)
    size = support[centers]
    f = windows(truth)[centers] / size
    out = []
    for predicted in x:
        p = ok & (predicted >= 20)
        g = windows(p)[centers] / size
        out.append(
            [
                ok.sum(),
                truth.sum(),
                p.sum(),
                (p & truth).sum(),
                2 * (f * g).sum(),
                (f**2 + g**2).sum(),
            ]
        )
    return np.array(out)


def transition(y: np.ndarray, x: np.ndarray, before: int, after: int) -> np.ndarray:
    """Check both arms on common correct starting cells and all entry/exit events."""
    valid = np.isfinite(y[before]) & np.isfinite(y[after])
    first = y[before] >= 20
    last = y[after] >= 20
    prior = x[before] >= 20
    later = x[after] >= 20
    initial = valid & (prior == first).all(axis=0)
    result = np.zeros((8, 3), dtype="i8")
    for j, which in enumerate(
        (first & ~last, first & last, ~first & last, ~first & ~last)
    ):
        q = initial & which
        result[j, 0] = q.sum()
        result[j, 1:] = (later & q).sum(axis=(1, 2))
    # Rows 4 through 7 hold intersections and unions for entry and exit.
    for k, start in enumerate((False, True)):
        event = valid & (first == start) & (last != start)
        predicted = valid & (prior == start) & (later != start)
        result[4 + 2 * k, 1:] = (event & predicted).sum(axis=(1, 2))
        result[5 + 2 * k, 1:] = (event | predicted).sum(axis=(1, 2))
    return result


def fraction(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def verify_pair(obj: dict, v: list, bound: float = 1.0e-12) -> None:
    for field, value in zip(ORDER, v, strict=True):
        if value is None or obj[field] is None:
            if obj[field] is not value:
                raise ValueError("Inconsistent missing score")
        elif not np.isclose(obj[field], value, atol=bound, rtol=0):
            raise ValueError(f"Mismatch in {field} {obj[field]} versus {value}")


def verification(section: dict, counts: np.ndarray, flow: np.ndarray) -> dict:
    """Exact contingency tables. Allow a small tolerance for single precision FSS."""
    scores = section["thresholds"]["20"]
    area, observed, forecast, hit, xy, xx = counts.T
    columns = (area, observed, forecast, hit, observed - hit, forecast - hit)
    for k, v in zip(KEYS, columns, strict=True):
        if not np.array_equal(v, scores["counts"][k]):
            raise ValueError(f"Incorrect contingency table {k}")
    fss = [fraction(*v) for v in zip(xy, xx, strict=True)]
    verify_pair(scores["fss33"], fss, 2.0e-7)
    for name, numer, denom in (
        ("detection", hit, observed),
        ("csi", hit, observed + forecast - hit),
        ("false_per_1000", (forecast - hit) * 1000, area - observed),
        ("far", forecast - hit, forecast),
    ):
        verify_pair(
            scores[name], [fraction(*v) for v in zip(numer, denom, strict=True)]
        )
    for lag, key in enumerate(("movement20", "two_hour20")):
        timing = section[key]
        for i, k in enumerate(FLOW):
            n, a, b = flow[lag, i]
            if timing[k]["eligible"] != n:
                raise ValueError(f"Incorrect transition coverage {k}")
            verify_pair(timing[k], [fraction(a, n), fraction(b, n)])
        for i, k in enumerate(("onset_csi", "exit_csi")):
            intersection, union = flow[lag, 4 + i * 2 : 6 + i * 2, 1:]
            verify_pair(
                timing[k],
                [fraction(a, b) for a, b in zip(intersection, union, strict=True)],
            )
    return {
        "fss33": fss,
        "cells": int(area[0]),
        "observed": int(observed[0]),
        "hits": hit.astype(int).tolist(),
        "false": (forecast - hit).astype(int).tolist(),
        "initial": flow[:, :4].tolist(),
    }


def changes(daily: dict) -> dict:
    """Influence of each launch, without dropping one from the actual decision."""
    x = np.array(list(daily.values()))
    total = x.sum(0)
    out = {}
    for issue, t in zip(daily, x, strict=True):

        def delta(a: np.ndarray) -> float | None:
            if np.any(a[:, 5] <= 0):
                return None
            return float(np.diff(a[:, 4] / a[:, 5])[0])

        out[issue] = {
            "delta": delta(t),
            "without": delta(total - t),
            "observed": int(t[0, 1]),
            "extra_hits": int(np.diff(t[:, 3])[0]),
            "extra_false": int(np.diff(t[:, 2] - t[:, 3])[0]),
        }
    return out


def bindings(root: Path, group: str, name: str, pin: str) -> tuple:
    if group not in ("fit", "reserve") or not re.fullmatch(
        "[a-z0-9][a-z0-9_-]{0,63}", name
    ):
        raise ValueError("Invalid completed experiment")
    path = root / "storm" / group
    maps = path / "products" / name
    done = maps / "verification"
    report = archive.read(done / "report.json", pin)
    signature = archive.read(done / "method.json", report["signature"])
    config = signature["registration"]
    independent = group == "reserve"
    if (
        config["group"] != group
        or config["name"] != name
        or report["independent"] != independent
        or config["rule"]["release"] != cases.REF
        or "physics" not in report["arms"]
    ):
        raise ValueError("Unknown assessment")
    if independent and (
        not signature["forecast"]
        or signature["quick"]
        or archive.read(path / "locked/receipt.json", signature["forecast"]) != config
    ):
        raise ValueError("Require original lock and full assessment")
    info = cases.load(root, group, config["plan"])
    files = []
    for role, parent in (
        ("control", path / "control"),
        ("products", maps),
        ("labels", path / "labels"),
    ):
        expected = signature["labels"] if role == "labels" else config[role]
        rec = archive.read(parent / "receipt.json", expected)
        method = archive.read(parent / "method.json", rec["method"])
        if method["plan"] != config["plan"]:
            raise ValueError("Different schedule")
        if role == "labels" and (
            method["forecast"] != signature["forecast"]
            or method["radar"] != config["radar"]
        ):
            raise ValueError("Different observations")
        if role == "products":
            if method["design"] != config["design"] or method["release"] != cases.REF:
                raise ValueError("Different candidate")
            arm = method["arms"].index("physics")
        files.append((parent, rec))
    work = set(report["files"])
    if (
        work != set(files[1][1]["files"])
        or independent
        and work != set(map(str, cases.launches(info)))
    ):
        raise ValueError("Missing forecasts")
    return report, info, files, arm, done


def read(info: dict, issue: str, files: list, arm: int) -> tuple:
    out = []
    for (parent, receipt), field in zip(files, ("base", "maps", "y"), strict=True):
        path = parent / f"{issue}.npz"
        if digest(path) != receipt["files"][issue]:
            raise ValueError("File changed after scoring")
        with np.load(path, allow_pickle=False) as z:
            archive.aligned(z, info, int(issue), receipt["method"])
            maps = z[field]
            out.append(maps[:, :, arm] if field == "maps" else maps)
    return tuple(out)


def run(root: Path, group: str, name: str, pin: str) -> None:
    report, info, files, arm, dest = bindings(root, group, name, pin)
    forecasts = 0
    frames = 0
    daily = {}
    sums = np.zeros((2, 2, 6))
    flow = np.zeros((2, 2, 8, 3), dtype="i8")
    for issue in sorted(report["files"]):
        base, model, obs = read(info, issue, files, arm)
        pairs = cases.pairs(info, int(issue))
        if (
            base.shape != model.shape
            or base.shape != obs.shape
            or base.shape != (len(pairs), 3, 128, 128)
            or not np.array_equal(base >= 35, model >= 35)
            or not np.array_equal(base[base >= 35], model[base >= 35])
        ):
            raise ValueError("Incomplete or unprotected maps")
        total = np.zeros((2, 6))
        for i, (_, lead) in enumerate(pairs):
            x = np.stack([base[i], model[i]], axis=1)
            y = obs[i]
            for k in range(3):
                h = int(lead) + k
                late = int(h >= 36)
                forecasts += 1
                if h <= 15 and not np.array_equal(x[k, 0], x[k, 1]):
                    raise ValueError("Forecast changed before F16")
                verified = frame(y[k], x[k])
                frames += int(verified[0, 0] > 0)
                sums[late] += verified
                if late:
                    total += verified
                for before in range(k):
                    flow[late, k - before - 1] += transition(y, x, before, k)
        daily[issue] = total
        LOG.info("Recounted %d/%d launches", len(daily), len(report["files"]))
    if report["count"] != frames or group == "reserve" and forecasts != info["frames"]:
        raise ValueError("Missing scan")
    rec = {
        "report": pin,
        "source": digest(Path(__file__)),
        "days": changes(daily),
        "forecasts": forecasts,
        "measured_frames": frames,
    }
    for i, key in enumerate(("earlier", "late")):
        rec[key] = verification(report["arms"]["physics"][key], sums[i], flow[i])
    LOG.info("Recount %s", freeze(dest / "recount.json", rec))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "reserve"))
    p.add_argument("name")
    p.add_argument("--report", required=True)
    a = p.parse_args()
    run(a.root, a.group, a.name, a.report)
