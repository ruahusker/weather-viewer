"""Development only. Check which forecast cues distinguish active from clear radar.

Stratify 2025 out-of-fold probabilities by original generator status, including
areas where r29a would prevent all returns. Previous radar is used for a
separate post-hoc stratification of common hits only. No candidate weights,
selection mask or other file accessible to the forecast is produced.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, product, recount, render

LOG = logging.getLogger(__name__)
GROUPS = (
    "blocked",
    "permitted_clear",
    "weak",
    "wet",
    "common",
    "remaining",
    "leaving",
    "new",
)
BANDS = ("earlier", "late")
PROBS = (
    0.0,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.65,
    0.80,
    1.01,
)
DELTA = (
    -1.01,
    -0.20,
    -0.12,
    -0.08,
    -0.05,
    -0.03,
    -0.02,
    -0.01,
    -0.005,
    0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.08,
    0.12,
    0.20,
    1.01,
)
RANGES = {
    "p20": PROBS,
    "p5": PROBS,
    "keep": PROBS,
    "direct": PROBS,
    "trend": DELTA,
    "change": DELTA,
}


def signals(x: np.ndarray, prev: np.ndarray | None) -> dict:
    """Use the same forecast probabilities as the candidate renderer."""
    fixed = x[..., 4] + x[..., 5] - x[..., 7]
    moving = x[..., 8] + x[..., 9] - x[..., 11]
    result = {
        "p20": x[..., 1],
        "p5": x[..., 0],
        "keep": x[..., 14],
        "direct": x[..., 18],
        "trend": 0.55 * fixed + 0.45 * moving,
    }
    if prev is not None:
        result["change"] = x[..., 1] - prev[..., 1]
    return result


def segments(y: np.ndarray, base: np.ndarray, dry: np.ndarray, k: int) -> dict:
    ok = np.isfinite(y[k])
    if np.any(dry[k] & (base[k] >= 5)):
        raise ValueError("Suppressed echo was issued")
    regions = {
        "blocked": ok & dry[k],
        "permitted_clear": ok & ~dry[k] & (base[k] < 5),
        "weak": ok & (base[k] >= 5) & (base[k] < 20),
        "wet": ok & (base[k] >= 20),
    }
    if not np.array_equal(sum(region.astype("i1") for region in regions.values()), ok):
        raise ValueError("Base forecast partition")
    if k:
        start = ok & np.isfinite(y[k - 1])
        initial = start & (base[k - 1] >= 20) & (y[k - 1] >= 20)
        regions["common"] = initial
        regions["remaining"] = initial & (base[k] >= 20)
        regions["leaving"] = initial & (base[k] < 20)
        regions["new"] = start & (y[k - 1] < 20) & (base[k] < 20)
    return regions


def counts() -> dict[str, np.ndarray]:
    return {
        key: np.zeros((2, len(GROUPS), len(edges) - 1, 3), dtype="f8")
        for key, edges in RANGES.items()
    }


def add(total: dict, band: int, regions: dict, truth: np.ndarray, cues: dict) -> None:
    for key, cue in cues.items():
        edges = RANGES[key]
        loc = np.searchsorted(edges, cue, side="right") - 1
        if np.any((loc < 0) | (loc >= len(edges) - 1)):
            raise ValueError("Signal outside physical bounds")
        for name, mask in regions.items():
            if not mask.any():
                continue
            idx = loc[mask]
            a = total[key][band, GROUPS.index(name)]
            for j, w in enumerate((None, truth[mask], cue[mask])):
                a[:, j] += np.bincount(idx, weights=w, minlength=len(a))


def ranking(a: np.ndarray) -> dict:
    """Approximate ROC area from ordered bins. Give half-credit for ties."""
    n, obs, pred = a.T
    neg = n - obs
    pairs = obs.sum() * neg.sum()
    if np.any(n < 0) or np.any(neg < 0) or np.any(obs < 0):
        raise ValueError("Inconsistent events")
    v = (obs * (np.cumsum(neg) - 0.5 * neg)).sum()
    return {
        "auc": float(v / pairs) if pairs else None,
        "total": int(n.sum()),
        "observed": int(obs.sum()),
        "sum": float(pred.sum()),
        "bins": a.tolist(),
    }


def run(root: Path, name: str, pin: str) -> None:
    report, info, files, _, done = recount.bindings(root, "fit", name, pin)
    registration = archive.read(done / "method.json", report["signature"])[
        "registration"
    ]
    spec, arms = product.settings(root, "fit", name, registration["design"])
    index = arms["physics"][0]
    loc, record, method = product.risks(root, spec, info)
    if index != 1 or method["group"] != "fit" or report["independent"]:
        raise ValueError("Require 2025 aligned forecasts")
    summed = counts()
    daily = {}
    for t in sorted(report["files"]):
        stats = counts()
        meta = archive.read(loc / f"{t}.json", record["files"][t])
        f = loc / f"{t}.npz"
        if digest(f) != meta["file"]:
            raise ValueError("Changed network probabilities")
        wx, _, key = archive.check(
            root, info, spec["plan"], int(t), "weather", meta["inputs"]["weather"]
        )
        base, _, obs = recount.read(info, t, files, 0)
        with np.load(f) as z, np.load(wx) as w, np.load(files[0][0] / f.name) as b:
            archive.aligned(z, info, int(t), record["method"])
            archive.aligned(w, info, int(t), key)
            dry = b["dry"]
            support = w["mask"]
            p = z["p"][:, :, index]
            centers = w["at"]
            leads = w["lead"]
        for j, h in enumerate(leads):
            prev = None
            for k in range(3):
                v = render.expand(p[j, k], support[j], tuple(centers[j]))
                if np.isfinite(obs[j, k]).any():
                    regions = segments(obs[j], base[j], dry[j], k)
                    add(
                        stats,
                        int(int(h) + k >= 36),
                        regions,
                        obs[j, k] >= 20,
                        signals(v, prev),
                    )
                prev = v
        daily[t] = {}
        for cue, a in stats.items():
            summed[cue] += a
            daily[t][cue] = [ranking(row)["auc"] for row in a[1]]
        LOG.info("Diagnosed %d/%d", len(daily), len(report["files"]))
    out = {
        "source": digest(Path(__file__)),
        "report": pin,
        "groups": GROUPS,
        "bounds": RANGES,
        "daily_late": daily,
    }
    for b, band in enumerate(BANDS):
        out[band] = {
            name: {k: ranking(a[b, j]) for k, a in summed.items()}
            for j, name in enumerate(GROUPS)
        }
        baseline = report["arms"]["physics"][band]["thresholds"]["20"]["counts"]
        for k, c in [("measured", "total"), ("observed_echo", "observed")]:
            if sum(out[band][g]["p20"][c] for g in GROUPS[:4]) != baseline[k][0]:
                raise ValueError("Missing calibration area")
    LOG.info("Diagnostic %s", freeze(done / "diagnostic.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--report", required=True)
    a = p.parse_args()
    run(a.root, a.name, a.report)
