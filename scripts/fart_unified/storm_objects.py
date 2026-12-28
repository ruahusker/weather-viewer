"""Independent development check of storm placement at actual and equal area.

A cell belongs to an object only at 20 dBZ or higher on the measured
footprint. Compare counts at two object sizes and two distances. Radar does
not supply the forecast budget or enter either forecast.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import placement, surface_scores
from scripts.fart_storm import archive, displacement
from scripts.fart_unified import (
    arrays,
    choices,
    compare,
    dry_diagnosis,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
LEVEL = 20
MINIMUM = (9, 121)
DISTANCES = (33, 99)
BANDS = ((16, 35), (36, 47), (48, 60), (36, 60))
GROUPS = ("extra", "fit")
NAMES = ("actual", "equal")
SECTIONS = ("all", "interior")
DRAWS = 8000


def common(fields: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Use exactly the forecast-only size and tie-break of placement.matched."""
    if (
        fields.shape != (2, *valid.shape)
        or valid.dtype != bool
        or not np.isfinite(fields[:, valid]).all()
    ):
        raise ValueError("Unaligned forecasts")
    active = (fields >= LEVEL) & valid
    n = int(active.sum(axis=(1, 2)).min())
    for f, b in zip(fields, active, strict=True):
        loc = np.flatnonzero(b)
        if len(loc) > n:
            b.fill(False)
            tie = loc.astype(np.uint64) * 2654435761 % 2**32
            b.flat[loc[np.lexsort((tie, -f.ravel()[loc]))[:n]]] = True
    if np.any(active.sum(axis=(1, 2)) != n):
        raise ValueError("Unequal forecast areas")
    return active


def assignments(a: np.ndarray, b: np.ndarray, inv: np.ndarray, r: int) -> tuple:
    """Pair each radar component at most once with a nearby forecast."""
    delta = (b[None] - a[:, None]) @ inv.T
    dist = np.linalg.norm(delta, axis=-1)
    accept = dist <= r
    penalty = (min(len(a), len(b)) + 1) * (r + 1)
    i, j = linear_sum_assignment(np.where(accept, dist, penalty))
    keep = accept[i, j]
    selected = dist[i[keep], j[keep]]
    return np.array([len(a), len(b), len(selected)], "i4"), selected


def frame(
    y: np.ndarray, forecasts: np.ndarray, valid: np.ndarray, matrix: np.ndarray
) -> tuple:
    if y.shape != valid.shape or y.ndim != 2 or not np.isfinite(y[valid]).all():
        raise ValueError("Missing radar comparison")
    inv = np.linalg.inv(matrix)
    actual = (forecasts >= LEVEL) & valid
    equal = common(forecasts, valid)
    counts = np.empty((2, 2, 2, 2, 2, 3), "i4")
    distances = {}
    for k, minimum in enumerate(MINIMUM):
        a, ea = displacement.centers(y >= LEVEL, valid, minimum)
        for j, values in enumerate((actual, equal)):
            for method, event in enumerate(values):
                b, eb = displacement.centers(event, valid, minimum)
                for m, (s, d) in enumerate(((a, b), (a[~ea], b[~eb]))):
                    for i, r in enumerate(DISTANCES):
                        at = (k, j, m, i, method)
                        counts[at], distances[at] = assignments(s, d, inv, r)
    return counts, distances


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype="d"), where=b > 0)


def summarize(counts: np.ndarray, issues: np.ndarray) -> dict:
    group, w = surface_scores.records(issues, draws=DRAWS)
    block = np.zeros((w.shape[1], 2, 3), "i8")
    np.add.at(block, group, counts)
    total = block.sum(0)
    if not np.array_equal(counts[:, 0, 0], counts[:, 1, 0]) or np.any(
        counts[:, :, 2] > counts[:, :, :2].min(2)
    ):
        raise ValueError("Inconsistent pair counts")
    all_rows = np.vstack(
        (total.reshape(1, 6), w @ block.reshape(len(block), 6))
    ).reshape(-1, 2, 3)
    n, called, paired = all_rows.transpose(2, 0, 1)
    data = {
        "observed": int(total[0, 0]),
        "called": total[:, 1].tolist(),
        "hits": total[:, 2].tolist(),
        "misses": (total[:, 0] - total[:, 2]).tolist(),
        "false": (total[:, 1] - total[:, 2]).tolist(),
        "weeks": len(block),
    }
    for key, x in (
        ("csi", ratio(paired, n + called - paired)),
        ("detection", ratio(paired, n)),
        ("precision", ratio(paired, called)),
        ("matched", paired),
        ("false_objects", called - paired),
    ):
        change = x[:, 1] - x[:, 0]
        data[key] = {
            "values": [float(v) if np.isfinite(v) else None for v in x[0]],
            "delta": float(change[0]) if np.isfinite(change[0]) else None,
            "ci": surface_scores.bounds(change[1:]),
        }
    return data


def policy(g: str) -> dict:
    if g not in GROUPS:
        raise ValueError("Development only")
    return {
        "group": g,
        "reference": compare.CONTROLS[g],
        "trial": dry_diagnosis.PINS[g],
        "outcomes": arrays.OUTCOMES[g],
        "minimum": list(MINIMUM),
        "km": list(DISTANCES),
        "dbz": LEVEL,
        "draws": DRAWS,
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                displacement,
                surface_scores,
                placement,
                arrays,
                compare,
                trio_score,
            )
        },
    }


def evaluate(root: Path, g: str) -> str:
    cv2.setNumThreads(1)
    spec = policy(g)
    path = root / "unified" / "objects"
    path.mkdir(exist_ok=True)
    sig = freeze(path / f"{g}-method.json", spec)
    ref = compare.Reference(root, g)
    home = window_maps.folder(root, g, dry_diagnosis.CONTROL)
    rec = archive.read(home / "receipt.json", spec["trial"])
    labels = arrays.receipt(root, g, "outcomes", spec["outcomes"])
    if set(rec["files"]) != set(ref.meta["files"]) or set(rec["files"]) != set(
        labels["files"]
    ):
        raise ValueError("Unmatched calendars")
    clocks = []
    rows = []
    matches = {}
    for j, key in enumerate(sorted(rec["files"]), 1):
        t = int(key)
        s, h, b, _ = ref.load(t)
        source = home / f"{t}.npz"
        if digest(source) != rec["files"][key]:
            raise ValueError("Changed forecast geometry")
        with np.load(source, allow_pickle=False) as z:
            mask = z["mask"].repeat(3, axis=0)
        row = choices.Pair(t, s, h, b, b, mask, np.empty((len(h), 0), "f"))
        m = trio_score.additional(home, rec, t, row)
        _, y = arrays.read_file(
            root / "unified" / g / "outcomes", labels, t, "y", (s, h)
        )
        for index in np.flatnonzero((h >= 16) & np.isfinite(y).any((1, 2))):
            z = y[index]
            use = mask[index] & np.isfinite(z)
            if not use.any():
                raise ValueError("Empty scene")
            matrix = displacement.projection(tuple(ref.info["centers"][s[index]]))
            values, d = frame(z, np.stack((b[index], m[index])), use, matrix)
            lead = int(h[index])
            clocks.append((t, lead))
            rows.append(values)
            for k, v in d.items():
                if len(v):
                    matches.setdefault(k, []).append((lead, v))
        if j % 4 == 0:
            LOG.info("%s %d/%d launches, %d scenes", g, j, len(rec["files"]), len(rows))
    a = np.stack(rows)
    issue, hour = np.array(clocks).T
    out = {}
    for lo, hi in BANDS:
        use = (hour >= lo) & (hour <= hi)
        band = {"frames": int(use.sum())}
        for k, j, m, i in np.ndindex(a.shape[1:5]):
            item = summarize(a[use, k, j, m, i], issue[use])
            med = []
            for method in range(2):
                r = [
                    v for h, v in matches.get((k, j, m, i, method), []) if lo <= h <= hi
                ]
                if sum(map(len, r)) != item["hits"][method]:
                    raise ValueError("Different match distances")
                med.append(float(np.median(np.concatenate(r))) if r else None)
            item["median_km"] = med
            tag = f"{MINIMUM[k]}-{NAMES[j]}-{SECTIONS[m]}-{DISTANCES[i]}"
            band[tag] = item
        out[f"{lo}-{hi}"] = band
    return freeze(path / f"{g}.json", {"method": sig, "bands": out})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=GROUPS)
    a = p.parse_args()
    LOG.info("Storm placement %s", evaluate(a.root, a.group))
