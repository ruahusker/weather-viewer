"""Decompose the standard two-hour clearing and retention test into eight paths.

The official metric uses the first and last radar hours. Count the middle
hour only when measured. This separates a continuous return from one that
actually fell below the threshold for an hour before reappearing.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, product
from scripts.fart_unified import (
    arrays,
    compare,
    daily,
    region_preds,
    satellite,
    timing_examples,
    timing_stability,
    trio_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
CENTER = {
    "extra": "acc614a82baab704226e6037c59753aabaacbf9ee824d2516b1d897289908236",
    "fit": "28f7992ccf41e3fb7dd38ea249cee631dca377ce658085cfca69a830d9947785",
    "triplets": timing_examples.CENTERED,
}
LABELS = ("000", "001", "010", "011", "100", "101", "110", "111")


def paths(y: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple:
    """Rows give observed, r29a and candidate three-bit states in time order."""
    if (
        y.shape != b.shape
        or y.shape != c.shape
        or y.ndim != 3
        or y.shape[0] != 3
        or np.isinf(y).any()
    ):
        raise ValueError("Three matched hours required")
    valid = np.isfinite(y)
    if not np.isfinite(b[valid]).all() or not np.isfinite(c[valid]).all():
        raise ValueError("Unpaired forecast")
    endpoints = valid[0] & valid[2]
    ok = endpoints & valid[1]

    def code(z: np.ndarray) -> np.ndarray:
        a = (z >= 20).astype("i4")
        return a[0] * 4 + a[1] * 2 + a[2]

    key = 64 * code(y) + 8 * code(b) + code(c)
    counts = np.bincount(key[ok], minlength=512).reshape(8, 8, 8)
    # First and last hours are still useful when the middle radar hour is missing.
    missing = endpoints & ~valid[1] & (y[0] >= 20) & (b[0] >= 20) & (c[0] >= 20)
    idx = 4 * (y[2] >= 20).astype("i4") + 2 * (b[2] >= 20).astype("i4") + (c[2] >= 20)
    lost = np.bincount(idx[missing], minlength=8).reshape(2, 2, 2)
    return counts, lost


def states(matrix: np.ndarray) -> dict:
    """Final wet counts after a dry gap and after continuous forecast wetness."""
    if matrix.shape != (2, 4, 4):
        raise ValueError("Expected two possible intermediate radar states")
    result = {}
    for label, table in [("r29a", matrix.sum(2)), ("candidate", matrix.sum(1))]:
        result[label] = {
            "wet_final": int(table[:, 1::2].sum()),
            "gap_then_wet": int(table[:, 1].sum()),
            "wet_throughout": int(table[:, 3].sum()),
            "gap_also_observed": int(table[0, 1]),
            "gap_not_observed": int(table[1, 1]),
        }
    result["gained_by_reentry"] = int(matrix[:, ::2, 1].sum())
    result["gained_by_continuing"] = int(matrix[:, ::2, 3].sum())
    result["lost_reentry"] = int(matrix[:, 1, ::2].sum())
    result["lost_continuing"] = int(matrix[:, 3, ::2].sum())
    return result


def summary(table: np.ndarray, lost: np.ndarray, card: dict) -> dict:
    if table.shape != (8, 8, 8) or lost.shape != (2, 2, 2):
        raise ValueError("Wrong transition table")
    result = {}
    for i, k in enumerate(("stale", "retained")):
        m = table[4 + i :: 2, 4:, 4:]
        unmeasured = lost[i]
        total = int(m.sum() + unmeasured.sum())
        baseline = int(m[:, 1::2].sum() + unmeasured[1].sum())
        candidate = int(m[:, :, 1::2].sum() + unmeasured[:, 1].sum())
        official = card["two_hour20"][k]
        if (
            total != official["eligible"]
            or abs((candidate - baseline) / max(1, total) - official["change"]) > 1e-9
        ):
            raise ValueError("Official totals cannot be reproduced")
        result[k] = {
            "eligible": total,
            "unmeasured_middle": int(unmeasured.sum()),
            "full_radar": states(m),
        }
    result["three_observations"] = int(table.sum())
    result["total_paths"] = {
        key: tab.astype(int).tolist()
        for key, tab in zip(
            ("radar", "r29a", "candidate"),
            (table.sum((1, 2)), table.sum((0, 2)), table.sum((0, 1))),
            strict=True,
        )
    }
    return result


def national(root: Path, group: str, rec: dict, folder: Path):
    outcomes = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    ref = compare.Reference(root, group)
    if set(rec["files"]) != set(ref.meta["files"]):
        raise ValueError("Incomplete launches")
    for key, pin in sorted(rec["files"].items()):
        t = int(key)
        s, h, b, _ = ref.load(t)
        _, y = arrays.read_file(
            root / "unified" / group / "outcomes", outcomes, t, "y", (s, h)
        )
        path = folder / f"{t}.npz"
        if digest(path) != pin:
            raise ValueError("Different forecasts")
        with np.load(path, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != rec["method"]
                or not np.array_equal(z["site"], s)
                or not np.array_equal(z["lead"], h)
            ):
                raise ValueError("Wrong site or valid time")
            m, mask = z["maps"], z["mask"]
        product.protect(
            m.reshape(-1, 3, 128, 128), b.reshape(-1, 3, 128, 128), mask, h[::3]
        )
        yield t, h, y, b, m


def daily_rows(root: Path, rec: dict, folder: Path):
    ref = folder.parent
    control = archive.read(ref / "receipt.json", region_preds.TRIPLETS)
    latest = arrays.receipt(
        root, "development", "outcomes", arrays.OUTCOMES["development"]
    )
    obs = archive.read(
        root / "unified/triplets/radar/receipt.json", timing_examples.SCANS
    )
    if len(rec["files"]) != 357 or set(rec["files"]) != set(control["files"]):
        raise ValueError("Incomplete daily forecasts")
    for key in sorted(control["files"]):
        t = int(key)
        (s, h), _ = arrays.read_file(
            root / "unified/development/outcomes", latest, t, "y"
        )
        pairs = [
            (name, int(hour) - 2) for name, hour in zip(s, h, strict=True) if hour >= 15
        ]
        path = ref / f"{t}.npz"
        if digest(path) != control["files"][key]:
            raise ValueError("Timing fields changed")
        with np.load(path, allow_pickle=False) as z:
            row = trio_maps.validate(z, t, control["method"], pairs)
        changes = trio_score.additional(folder, rec, t, row)
        y = trio_score.retrieve(root, pairs, t, obs["files"], latest, row.mask)[0]
        yield t, row.h, y, row.b, changes


def run(root: Path, group: str, name: str, maps: str, score: str) -> None:
    if group not in CENTER or (
        name == "centered"
        and (maps != CENTER[group] or score != timing_stability.BASELINE[group])
    ):
        raise ValueError("Only signed development maps")
    folder = window_maps.folder(root, group, name)
    rec = archive.read(folder / "receipt.json", maps)
    daily_batch = group == "triplets"
    report = archive.read(
        (folder / "timing" if daily_batch else folder) / "report.json", score
    )
    if set(report["files"]) != set(rec["files"]):
        raise ValueError("Forecast and verification clocks disagree")
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    groups = ["all", "separated"] if daily_batch else ["all"]
    bands = ("earlier", "late")
    result = {
        "labels": list(LABELS),
        "group": group,
        "forecast": name,
        "maps": maps,
        "score": score,
        "code": digest(Path(__file__)),
    }
    tallies = {
        (g, k): (np.zeros((8, 8, 8), "i8"), np.zeros((2, 2, 2), "i8"))
        for g in groups
        for k in bands
    }
    rows = (
        daily_rows(root, rec, folder)
        if daily_batch
        else national(root, group, rec, folder)
    )
    for t, h, y, base, candidate in rows:
        if len(h) % 3 or not np.all(np.diff(h.reshape(-1, 3), axis=1) == 1):
            raise ValueError("Missing adjacent hours")
        far = daily.distant(t + h, ref).reshape(-1, 3).all(1)
        for i in range(0, len(h), 3):
            clip = slice(i, i + 3)
            table, missing = paths(y[clip], base[clip], candidate[clip])
            band = "late" if h[i + 2] >= 36 else "earlier"
            for g in groups:
                if g == "separated" and not far[i // 3]:
                    continue
                a, b = tallies[g, band]
                a += table
                b += missing
    for g in groups:
        card = report["separate"] if g == "separated" else report
        result[g] = {k: summary(*tallies[g, k], card[k]) for k in bands}
        for k in ("stale", "retained"):
            v = result[g]["late"][k]
            LOG.info(
                "%s %s %s, unknown middle %d",
                g,
                k,
                v["full_radar"],
                v["unmeasured_middle"],
            )
    out = root / "unified" / "timing-paths"
    out.mkdir(exist_ok=True)
    LOG.info("Paths %s %s", group, freeze(out / (name + "-" + group + ".json"), result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=CENTER)
    ap.add_argument("--other", nargs=3, metavar=("NAME", "FORECAST", "REPORT"))
    a = ap.parse_args()
    if a.other:
        run(a.root, a.group, *a.other)
    else:
        run(
            a.root,
            a.group,
            "centered",
            CENTER[a.group],
            timing_stability.BASELINE[a.group],
        )
