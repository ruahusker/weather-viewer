"""Check the probability of rain precisely where a forecast edit was proposed."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, choices, quality, risk, risk_maps, train

LOG = logging.getLogger(__name__)


def scores(prob: np.ndarray, x: choices.Pair, y: np.ndarray) -> np.ndarray:
    valid = np.isfinite(y) & x.mask
    if (
        y.shape != x.b.shape
        or prob.shape != (len(y), len(risk_maps.PROBS), 32, 32)
        or not np.array_equal(prob[:, 0], x.p[..., 1])
        or not np.all((prob >= 0) & (prob <= 1))
    ):
        raise ValueError("Inconsistent probability evaluation")
    wet = valid & (y >= 20)
    old = x.b >= 20
    new = x.m >= 20
    groups = np.stack(
        [valid, valid & old, valid & new & ~old, valid & old & ~new], 1
    ).reshape(len(y), 4, -1)
    event = wet.reshape(len(y), 1, -1)
    obs = np.stack(
        [np.count_nonzero(groups, axis=2), np.count_nonzero(groups & event, axis=2)], -1
    )
    results = []
    for j in range(prob.shape[1]):
        field = risk_maps.enlarge(prob[:, j], x.mask).reshape(len(y), 1, -1)
        forecast = np.sum(groups * field, axis=2, dtype="d")
        loss = np.sum(groups * (field - event.astype("f")) ** 2, axis=2, dtype="d")
        results.append(np.concatenate((obs, np.stack([forecast, loss], -1)), -1))
    return np.stack(results, 2)


def report(group: str, t: np.ndarray, h: np.ndarray, v: np.ndarray) -> dict:
    if v.shape != (len(h), len(risk.GROUPS), len(risk_maps.PROBS), 4) or len(h) != len(
        t
    ):
        raise ValueError("Missing edit group")
    periods = (t + h) // 168 if group == "development" else t // 168
    summary = {}
    for lo, hi in ((13, 35), (36, 60), (36, 47), (48, 60)):
        use = (h >= lo) & (h <= hi)
        if not use.any():
            summary[f"{lo}-{hi}"] = {key: {"count": 0} for key in risk.GROUPS}
            continue
        rows = {}
        for j, key in enumerate(risk.GROUPS):
            blocks = quality.boot(
                periods[use], v[use, j].reshape(use.sum(), -1)
            ).reshape(-1, len(risk_maps.PROBS), 4)
            counts, wet, targets, error = np.moveaxis(blocks, -1, 0)
            nz = (counts[:, 0] > 0) & (error[:, 0] > 0)
            if not nz[0]:
                rows[key] = {"count": int(counts[0, 0])}
                continue
            rows[key] = {
                "count": int(counts[0, 0]),
                "observed": float(wet[0, 0] / counts[0, 0]),
                "predicted": (targets[0] / counts[0]).tolist(),
                "brier": (error[0] / counts[0]).tolist(),
                "relative_error": quality.summary(error[nz] / error[nz, :1] - 1),
                "valid_draws": int(nz.sum() - 1),
                "weeks_with_events": len(np.unique(periods[use & (v[:, j, 0, 0] > 0)])),
            }
        summary[f"{lo}-{hi}"] = rows
    return summary


def run(root: Path, group: str, pin: str) -> None:
    home = train.folder(root, "risk") / group
    ref = risk_maps.Parents(root, group)
    rec = archive.read(home / "receipt.json", pin)
    meta = archive.read(home / "method.json", rec["method"])
    if (
        any(meta[k] != v for k, v in risk_maps.policy(group).items())
        or meta["outputs"] != list(risk_maps.PROBS)
        or set(map(int, rec["files"])) != set(ref.issues)
    ):
        raise ValueError("Unregistered predictions")
    truth = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    days = []
    leads = []
    stats = []
    for t in ref.issues:
        x, _ = ref.get(t)
        _, p = arrays.read_file(home, rec, t, "p", (x.s, x.h))
        (site, h), y = arrays.read_file(
            root / "unified" / group / "outcomes", truth, t, "y"
        )
        ix = (h >= 13) & arrays.same_year(t, h)
        if not np.array_equal(site[ix], x.s) or not np.array_equal(h[ix], x.h):
            raise ValueError("Unmatched radar")
        days.append(np.full(len(x.s), t))
        leads.append(x.h)
        stats.append(scores(p, x, y[ix]))
    data = report(
        group, np.concatenate(days), np.concatenate(leads), np.concatenate(stats)
    )
    LOG.info(
        "Risk results %s %s",
        group,
        freeze(
            home / "errors.json",
            {
                "forecast": pin,
                "group": group,
                "labels": arrays.OUTCOMES[group],
                "names": list(risk_maps.PROBS),
                "code": digest(Path(__file__)),
                "bands": data,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(risk_maps.PARENTS))
    ap.add_argument("pin")
    a = ap.parse_args()
    run(a.root, a.group, a.pin)
