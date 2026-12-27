"""Audit the rolling FART station ledger against already settled observations.

Separate the saved unadjusted neural core from the final station fields,
and the final station fields from the adaptive layer alone. Multiple other
corrections are present in the first contrast so it is never labeled a
specific component's effect.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains import feedback as f
from pipeline.plains.archive import catalog
from pipeline.plains.coverage import BASE
from pipeline.plains.observations import hour, instant
from pipeline.plains.records import target_ids
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def assess(
    obs: np.ndarray,
    issued: np.ndarray,
    base: np.ndarray,
    core: np.ndarray | None,
    event: bool = False,
) -> dict:
    valid = np.isfinite(obs) & np.isfinite(issued) & np.isfinite(base)
    if not valid.any():
        return {}
    y = obs[valid].astype(float)
    p = issued[valid].astype(float)
    b = base[valid].astype(float)
    if event and (not np.isin(y, (0, 1)).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Unrecognized observation or probability")

    def error(p: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (p - t) ** 2 if event else np.abs(p - t)

    report = {
        "n": len(y),
        "observed": float(y.mean()),
        "pairs_changed_by_rolling": int((p != b).sum()),
        "score": float(error(p, y).mean()),
        "before_rolling": float(error(b, y).mean()),
        "bias": float((p - y).mean()),
        "rms": float(np.sqrt(np.mean((p - y) ** 2))),
    }
    if core is not None:
        before = core[valid]
        use = np.isfinite(before)
        if use.any():
            report["core_pairs"] = int(use.sum())
            report["core_score"] = float(error(before[use], y[use]).mean())
            report["issued_matched"] = float(error(p[use], y[use]).mean())
    if event:
        report["events"] = int(y.sum())
        bins = np.array([0.0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01])
        bin_ids = np.digitize(p, bins) - 1
        reliability = []
        for k in np.unique(bin_ids):
            use = bin_ids == k
            reliability.append(
                [
                    float(bins[k]),
                    int(use.sum()),
                    float(p[use].mean()),
                    float(y[use].mean()),
                ]
            )
        report["reliability"] = reliability
    return report


def exposure(times: np.ndarray, now: int) -> list[dict]:
    """Match the historical size rules in the running learner."""
    valid = times[:, None] + f.LEADS
    split = now - f.HOLD
    rows = []
    for low, high in f.GROUPS:
        active = (f.LEADS >= low) & (f.LEADS <= high)
        train = (valid <= split) & (valid > now - f.DAYS * 24) & active
        check = (times[:, None] > split) & (valid <= now) & active
        earlier = int(np.count_nonzero(times <= split))
        fit = int(np.unique(valid[train]).size)
        later = int(np.unique(valid[check]).size)
        tests = int(check.any(1).sum())
        rows.append(
            {
                "range": [low, high],
                "earlier_issues": earlier,
                "fit_hours": fit,
                "check_hours": later,
                "check_issues": tests,
                "enough_time": earlier >= 48
                and fit >= 48
                and later >= 24
                and tests >= 12,
            }
        )
    return rows


def audit(root: Path, cutoff: int, version: str) -> dict:
    if cutoff > hour(datetime.now(UTC)) - 2:
        raise ValueError("Allow reports to settle before interpreting trends")
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    gauges = np.array([bool(sites[i]["asos"] and sites[i]["gauge"]) for i in ids])
    cases = f.recent(cutoff, version, ids, folder=root)
    if cases is None or cases.published is None:
        raise ValueError("No saved issued station forecasts")
    raw = np.full((*cases.actual.shape[:-1], len(f.LINEAR)), np.nan, "f")
    files = {}
    for i, t in enumerate(cases.issue):
        path = f.file_at(int(t), root)
        with np.load(path) as a:
            if "core" in a:
                raw[i] = a["core"]
        files[path.name] = sha(path)
    report = {
        "version": version,
        "cutoff": instant(cutoff).isoformat(),
        "first": instant(int(cases.issue.min())).isoformat(),
        "count": len(cases.issue),
        "station_count": len(ids),
        "gauges": int(gauges.sum()),
        "hashes": files,
        "history": exposure(cases.issue, cutoff),
        "leads": {},
    }
    for i, h in enumerate(f.LEADS):
        keep = cases.valid[:, i] <= cutoff
        if not keep.any():
            continue
        observed = cases.actual[keep, i]
        observed[:, ~gauges, f.LABELS.index("wet_hour")] = np.nan
        block = {"issuances": int(keep.sum()), "fields": {}}
        for j, name in enumerate(f.LABELS):
            event = j >= len(f.LINEAR)
            result = assess(
                observed[..., j],
                cases.published[keep, i, :, j],
                cases.base[keep, i, :, j],
                None if event else raw[keep, i, :, j],
                event,
            )
            if result:
                block["fields"][name] = result
        report["leads"][str(h)] = block
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=BASE / "feedback")
    p.add_argument("--version", default="fart-conus-v2a")
    p.add_argument("--through", required=True)
    a = p.parse_args()
    cutoff = hour(datetime.strptime(a.through, "%Y%m%d%H").replace(tzinfo=UTC))
    report = audit(a.folder, cutoff, a.version)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    LOG.info("Matched %d compatible issues, %s", report["count"], report["history"][0])
