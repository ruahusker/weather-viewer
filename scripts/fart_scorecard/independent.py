"""Verification only, after FART decisions. Compare with HRRR on identical support.

This program accepts a one-way export and never opens the forecast workspace.
Report both calendars using the same launches for all three forecasts. Keep
every site and lead of an issue together when drawing uncertainty intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_scorecard import daily
from scripts.fart_scorecard import held_schedule as plan

LOG = logging.getLogger(__name__)


def inputs(path: Path, pin: str) -> tuple[dict, dict]:
    plan.check_path(path)
    rec = daily.read(path / "cases/receipt.json", pin)
    proof = daily.read(path / "selection.json", rec["selection"])
    if (
        proof["comparison_only"] is not True
        or proof["independent"] is not True
        or proof["recipe"] != plan.RECIPE
        or proof["choice"] != plan.CHOICE
        or proof["name"] != plan.NAME
        or proof["reference"] != "r29a"
        or not re.fullmatch("[0-9a-f]{64}", proof["official"])
        or set(proof["failed"]) != {"main", "sensitivity"}
        or proof["sources"][plan.__name__] != digest(Path(plan.__file__))
    ):
        raise ValueError("Unrecognized post-decision export")
    counts, hours = plan.summarize(rec["schedule"])
    if rec["measured"] != counts or set(rec["files"]) != set(hours):
        raise ValueError("An available comparison is missing")
    for key, sha in sorted(rec["files"].items()):
        p = path / "cases" / key
        if p.is_symlink() or digest(p) != sha:
            raise ValueError("Altered independent pair")
        with np.load(p, allow_pickle=False) as z:
            daily.validate_clock(int(z["time"]), int(z["lead"]), key, year=2026)
            if str(z["method"]) != rec["selection"] or sorted(
                z["site"].tolist()
            ) != sorted(hours[key]):
                raise ValueError("Unmatched clock or sensor")
    return rec, hours


def aggregate(path: Path, files: dict, hours: dict) -> dict:
    rows = []
    grids = set()
    if set(files) != set(hours):
        raise ValueError("Missing verification hours")
    for key, sha in sorted(files.items()):
        p = path / "scores" / key
        if p.is_symlink() or digest(p) != sha:
            raise ValueError("Changed result")
        with np.load(p, allow_pickle=False) as z:
            grids.add(json.loads(str(z["meta"]))["grid"])
            t, h = int(z["time"]), int(z["lead"])
            daily.validate_clock(t, h, key, year=2026)
            a = {k: z[k] for k in daily.FIELDS}
        if sorted(a["site"].tolist()) != sorted(hours[key]):
            raise ValueError("Unmatched radar sites")
        keep = np.array([hours[key][s] for s in a["site"]], dtype=bool)
        rows.append(
            {
                **a,
                "valid": np.full(len(keep), t + h),
                "lead": np.full(len(keep), h),
                "kept": keep,
            }
        )
    data = {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}
    if len(grids) != 1 or len(
        set(zip(data["site"], data["valid"], strict=True))
    ) != len(data["site"]):
        raise ValueError("Different grids or repeated independent site-hours")
    return data


def report(data: dict, measured: dict) -> dict:
    kept = data.pop("kept")
    results = {}
    for group, sel in (("main", np.ones_like(kept)), ("sensitivity", kept)):
        subset = {k: v[sel] for k, v in data.items()}
        h = subset["lead"]
        counts = [int(((h >= i) & (h <= j)).sum()) for i, j in daily.BANDS[:3]]
        if counts != measured[group]:
            raise ValueError("Unmatched measured calendar")
        results[group] = daily.groups(subset, plan.NAME, by_issue=True)
    return results


def main(path: Path, pin: str, workers: int) -> str:
    rec, hours = inputs(path, pin)
    files, receipt = daily.run_jobs(
        path, pin, workers, rec, plan.NAME, year=2026, reader=Path(__file__)
    )
    data = aggregate(path, files, hours)
    return freeze(
        path / "summary.json",
        {
            "receipt": receipt,
            "scheduled": plan.NOMINAL,
            "measured": rec["measured"],
            "groups": report(data, rec["measured"]),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1, choices=(1, 2))
    LOG.info("Independent comparison receipt %s", main(**vars(p.parse_args())))
