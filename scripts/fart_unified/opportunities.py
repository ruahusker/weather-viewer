"""Check 6 km signals in suppressed onset, clearing and relapse on fixed radar cells.

No fitting or forecast changes. The two previous forecast hours are available
from the original launch. Earlier measured echoes select scoring groups only.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    compare,
    outcomes,
    patch_store,
    patches,
    risk,
    transition_inputs,
)
from scripts.fart_unified import patch_discrimination as disc

LOG = logging.getLogger(__name__)
GROUPS = ("all", "below", "dry", "new_dry", "hit_one", "hit_two", "gap", "unbroken")
SIGNALS = (
    "rh_point",
    "rh_peak",
    "rh_p90",
    "rh_fraction",
    "rh_change",
    "convergence_peak",
    "lift_peak",
    "instability_peak",
    "stability",
    "lift_change",
    "convergence_change",
)
BANDS = disc.BANDS
DRAWS = 8000


def bins(
    target: np.ndarray,
    base: np.ndarray,
    dry: np.ndarray,
    domain: np.ndarray,
    sites: np.ndarray,
    hours: np.ndarray,
) -> np.ndarray:
    """Keep true previous hits fixed. Never cross a triplet boundary."""
    if (
        target.shape != (len(hours), 128, 128)
        or any(a.shape != target.shape for a in (base, dry, domain))
        or len(hours) % 3
        or not len(hours)
        or sites.shape != hours.shape
        or not np.all(sites.reshape(-1, 3) == sites[::3, None])
        or not (np.diff(hours.reshape(-1, 3), axis=1) == 1).all()
        or dry.dtype != bool
        or domain.dtype != bool
        or np.isinf(target).any()
        or not np.isfinite(base[domain]).all()
        or not np.array_equal(domain[::3], domain[1::3])
        or not np.array_equal(domain[::3], domain[2::3])
        or len(set(zip(sites, hours, strict=True))) != len(sites)
        or np.any((base >= 5) & dry & domain)
    ):
        raise ValueError("Broken forecast or radar triples")
    ok = np.isfinite(target) & domain
    wet = ok & (target >= 20)
    hit = wet & (base >= 20)
    one, two, gap, start = [np.zeros_like(ok) for _ in range(4)]
    one[1:] = hit[:-1] & ok[1:]
    start[1:] = ok[:-1] & ~wet[:-1] & ok[1:] & dry[1:]
    one[::3] = start[::3] = False
    two[2::3] = hit[::3] & ok[2::3]
    # A gap refers to a one-hour break in the r29a forecast. Earlier
    # measurements are unnecessary for this subdivision once a hit is known.
    gap[2::3] = two[2::3] & (base[1::3] < 20)
    groups = [ok, ok & (base < 20), ok & dry, start, one, two, gap, two & ~gap]
    raw = [risk.pool(x) * 16 for g in groups for x in (g, g & wet)]
    return np.stack(raw, -1).astype("u1")


def signals(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ranks from the current and trailing forecasts with shared coverage."""
    current, present = disc.fields(x)
    d = len(patches.DRIVERS)
    old = x[:, :3].reshape(-1, 3, 32, 32, patches.WIDTH)
    available = present & (old[..., -1] > 0).all(1)
    fields = current.reshape(*present.shape, 5, d).astype("f")
    previous = old[:, 2, :, :, d : 2 * d].astype("f")
    mean, top, p90, frac = (fields[..., j, :] for j in (1, 2, 3, 4))
    point = fields[..., 0, :]
    values = np.stack(
        [
            point[..., 3],
            top[..., 3],
            p90[..., 3],
            frac[..., 3],
            mean[..., 3] - old[:, 1, :, :, 3],
            top[..., 0],
            top[..., 1],
            top[..., 2],
            mean[..., 4],
            top[..., 1] - previous[..., 1],
            top[..., 0] - previous[..., 0],
        ],
        -1,
    )
    if (
        not np.isfinite(values).all()
        or (np.abs(frac) > 1.001).any()
        or (frac < 0).any()
    ):
        raise ValueError("Unknown physics scale")
    return values, available


def groups_for_issue(
    root: Path, ref: compare.Reference, pool: patch_store.Source, labels: dict, t: int
) -> tuple:
    group = ref.info["group"]
    s, h, base, dry = ref.load(t)
    path = root / "storm" / group / "labels" / f"{t}.npz"
    if digest(path) != labels["files"][str(t)]:
        raise ValueError("Different targets")
    with np.load(path, allow_pickle=False) as data:
        archive.aligned(data, ref.info, t, labels["method"])
        y = data["y"].reshape(-1, 128, 128)
    z, valid = signals(pool.read(t, s, h))
    mask = np.stack([transition_inputs.geography(str(site)) for site in s])
    counts = bins(y, base, dry, mask, s, h) * valid[..., None]
    tables = np.stack(
        [disc.count_groups(z, counts, h, sc == "same_site") for sc in disc.SCOPES]
    )
    # Count measured pixels where at least part of the forecast footprint
    # exceeds the pre-registered deep humidity threshold.
    f = z[..., SIGNALS.index("rh_fraction")] > 0
    support = []
    for _, lo, hi in BANDS:
        subset = (h >= lo) & (h <= hi)
        a = counts[subset]
        support.append(np.stack((a.sum((0, 1, 2)), a[f[subset]].sum(0))))
    return tables, np.stack(support)


def report(tables: np.ndarray, times: np.ndarray) -> dict:
    """Use the same issue-week multiplicities for every paired difference."""
    groups, draws = surface_scores.records(times, draws=DRAWS)
    result = {}
    for i, scope in enumerate(disc.SCOPES):
        result[scope] = {}
        for j, (band, _, _) in enumerate(BANDS):
            row = {}
            for k, kind in enumerate(GROUPS):
                a = late_decision.combine(tables[:, i, j, k], groups, draws)
                if not (a[..., 1] == a[..., :1, 1]).all():
                    raise ValueError("Inconsistent samples")
                keep = a[:, 0, 1] > 0
                if not keep[0]:
                    row[kind] = None
                    continue
                v = a[keep, :, 0] / a[keep, :, 1]
                score = {"pairs": int(a[0, 0, 1]), "draws": int(keep.sum() - 1)}
                for m, name in enumerate(SIGNALS):
                    x = v[:, m]
                    delta = x - v[:, 0]
                    score[name] = {
                        "auc": float(x[0]),
                        "delta": float(delta[0]),
                        "ci": surface_scores.bounds(x[1:]) if len(x) > 1 else None,
                        "delta_ci": surface_scores.bounds(delta[1:])
                        if len(x) > 1
                        else None,
                    }
                row[kind] = score
            result[scope][band] = row
    return result


def run(root: Path, group: str, pin: str) -> None:
    pool = patch_store.Source(root, group, pin)
    ref = compare.Reference(root, group)
    target = outcomes.PINS[group]
    labels = archive.read(root / "storm" / group / "labels" / "receipt.json", target)
    issues = cases.launches(ref.info)
    rows = []
    start = time.monotonic()
    for j, t in enumerate(issues, 1):
        rows.append(groups_for_issue(root, ref, pool, labels, t))
        if j == 1 or j % 4 == 0:
            LOG.info("Support %d/%d in %.1fs", j, len(issues), time.monotonic() - start)
    terms, support = (np.stack(a) for a in zip(*rows, strict=True))
    folder = pool.folder / "diagnostics"
    folder.mkdir(exist_ok=True)
    result = freeze(
        folder / "opportunities.json",
        {
            "group": group,
            "pool": pin,
            "control": compare.CONTROLS[group],
            "labels": target,
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    compare,
                    patch_store,
                    disc,
                    risk,
                    transition_inputs,
                    late_decision,
                    surface_scores,
                )
            },
            "method": digest(Path(__file__)),
            "issues": issues,
            "scopes": disc.SCOPES,
            "bands": BANDS,
            "groups": GROUPS,
            "signals": SIGNALS,
            "draws": DRAWS,
            "totals": support.sum(0).tolist(),
            "table": report(terms, np.array(issues)),
            "counts": support.tolist(),
            "terms": terms.tolist(),
        },
    )
    LOG.info("Native support %s %s", group, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=patch_store.GROUPS)
    parser.add_argument("pool")
    args = parser.parse_args()
    run(args.root, args.group, args.pool)
