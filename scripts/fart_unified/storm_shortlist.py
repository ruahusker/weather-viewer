"""Separate more centroids from better placement with same-frame shortlists."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import history_maps
from scripts.fart_unified import storm_objects as obj

LOG = logging.getLogger(__name__)
RANKS = ("area", "peak")


def select(events: np.ndarray, values: np.ndarray, minimum: int) -> tuple:
    """Return two ranked lists of centers of the same visible objects."""
    if (
        events.dtype != bool
        or values.shape != events.shape
        or values.ndim != 2
        or minimum < 1
    ):
        raise ValueError("Different label grid")
    n, label, stats, centers = cv2.connectedComponentsWithStats(
        events.astype("u1"), connectivity=8
    )
    area = stats[:, cv2.CC_STAT_AREA].astype("i8")
    loc = np.flatnonzero((area >= minimum) & (np.arange(n) > 0))
    peak = np.full(n, -np.inf, "d")
    np.maximum.at(peak, label[events], values[events])
    if not np.isfinite(peak[loc]).all():
        raise ValueError("Nonfinite echo")
    code = (
        stats[:, cv2.CC_STAT_TOP].astype("i8") * values.shape[1]
        + stats[:, cv2.CC_STAT_LEFT]
    )
    tie = (code[loc] * 2654435761) % (2**32)
    return tuple(
        centers[loc[np.lexsort((tie, -second[loc], -first[loc]))]]
        for first, second in ((area, peak), (peak, area))
    )


def matched(
    y: np.ndarray, fields: np.ndarray, use: np.ndarray, projection: np.ndarray
) -> np.ndarray:
    if y.shape != use.shape or not np.isfinite(y[use]).all():
        raise ValueError("Different valid footprint")
    inv = np.linalg.inv(projection)
    out = np.empty((2, 2, 2, 2, 2, 3), "i4")
    selected = obj.common(fields, use)
    actual = (fields >= obj.LEVEL) & use
    for k, minimum in enumerate(obj.MINIMUM):
        a, _ = obj.displacement.centers(y >= obj.LEVEL, use, minimum)
        for j, events in enumerate((actual, selected)):
            sets = [select(e, x, minimum) for e, x in zip(events, fields, strict=True)]
            for s, ranks in enumerate(zip(*sets, strict=True)):
                n = min(map(len, ranks))
                for i, r in enumerate(obj.DISTANCES):
                    for p, b in enumerate(ranks):
                        out[k, j, s, i, p], _ = obj.assignments(a, b[:n], inv, r)
    if not np.array_equal(out[..., 0, :2], out[..., 1, :2]):
        raise ValueError("Unpaired number of storms")
    return out


def run(root: Path, group: str) -> str:
    spec = obj.policy(group)
    cv2.setNumThreads(1)
    folder = root / "unified" / "objects"
    sig = freeze(
        folder / f"{group}-counts-method.json",
        {"original": spec, "ranks": list(RANKS), "source": digest(Path(__file__))},
    )
    control = history_maps.Forecasts(root, group)
    path = obj.window_maps.folder(root, group, obj.dry_diagnosis.CONTROL)
    rec = archive.read(path / "receipt.json", spec["trial"])
    label = obj.arrays.receipt(root, group, "outcomes", spec["outcomes"])
    issues = []
    records = []
    for j, t in enumerate(control.issues, 1):
        row, _ = control.get(t)
        updated = obj.trio_score.additional(path, rec, t, row)
        _, y = obj.arrays.read_file(
            root / "unified" / group / "outcomes", label, t, "y", (row.s, row.h)
        )
        for k in np.flatnonzero((row.h >= 16) & np.isfinite(y).any((1, 2))):
            grid = obj.displacement.projection(
                tuple(control.ref.info["centers"][row.s[k]])
            )
            valid = row.mask[k] & np.isfinite(y[k])
            fields = np.stack([row.b[k], updated[k]])
            records.append(matched(y[k], fields, valid, grid))
            issues.append((t, int(row.h[k])))
        if j % 4 == 0:
            LOG.info("%s %d/%d matched issues", group, j, len(control.issues))
    t, h = np.array(issues).T
    stack = np.stack(records)
    results = {}
    for lo, hi in obj.BANDS:
        use = (h >= lo) & (h <= hi)
        band = {"frames": int(use.sum())}
        for k, j, s, i in np.ndindex(stack.shape[1:5]):
            tag = f"{obj.MINIMUM[k]}-{obj.NAMES[j]}-{RANKS[s]}-{obj.DISTANCES[i]}"
            x = obj.summarize(stack[use, k, j, s, i], t[use])
            band[tag] = x
        results[f"{lo}-{hi}"] = band
    return freeze(folder / f"{group}-counts.json", {"method": sig, "bands": results})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=obj.GROUPS)
    a = p.parse_args()
    LOG.info("Equal-count scores %s", run(a.root, a.group))
