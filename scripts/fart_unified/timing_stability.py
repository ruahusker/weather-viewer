"""Check whether late echo clearing survives removal of any one weather week.

Use only the saved paired counts of a previously verified development run.
Focus on one- and two-hour 20 dBZ outcomes. Keep both a common-hit and a
fixed-r29a-hit denominator. Never omit a week in the official score.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import satellite, trio_score, verification, window_maps

LOG = logging.getLogger(__name__)
BASELINE = {
    "extra": "0ca77a1268b38a897a7d81494c9046c9ba6963e7c3c93ce22cfd1b19eee1dc66",
    "fit": "7787ded9ac287864a57781f2b11d6124459770d54ef4399ec3363fb5648410f4",
    "triplets": "9a4a760299e9b827c6393a53de42deb633c784d028fe808aa832d94eec2b8ae8",
}


def influence(start: np.ndarray, counts: np.ndarray) -> dict:
    """Use the same seven-day blocks as the official movement score."""
    if (
        start.ndim != 1
        or len(start) == 0
        or counts.shape != (len(start), 3)
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 0).any()
        or np.any(counts[:, 1:] > counts[:, :1])
    ):
        raise ValueError("Invalid paired counts")
    weeks, idx = np.unique((start - start.min()) // 168, return_inverse=True)
    agg = np.zeros((len(weeks), 3), "i8")
    np.add.at(agg, idx, counts)
    den, a, b = agg.sum(0)
    if den == 0:
        raise ValueError("No common events")
    diff = agg[:, 2] - agg[:, 1]
    left = den - agg[:, 0]
    changes = (b - a - diff[left > 0]) / left[left > 0]
    return {
        "eligible": int(den),
        "r29a": int(a),
        "candidate": int(b),
        "net": int(b - a),
        "change": float((b - a) / den),
        "weeks": len(weeks),
        "eligible_weeks": int((agg[:, 0] > 0).sum()),
        "higher": int((diff > 0).sum()),
        "lower": int((diff < 0).sum()),
        "unchanged_with_events": int(((diff == 0) & (agg[:, 0] > 0)).sum()),
        "omit_one": [float(changes.min()), float(changes.max())]
        if len(changes) == len(weeks)
        else None,
    }


def summarize(data: dict, card: dict) -> dict:
    response = {}
    for span, key in enumerate(["movement20", "two_hour20"], 1):
        ok = (
            data["pair_primary"].astype(bool)
            & (data["pair_base"] >= 36)
            & (data["pair_span"] == span)
        )
        fields = data["pair_common"][ok]
        start = data["pair_start"][ok]
        measured = card["late"][key]
        if len(fields) != measured["pairs"]:
            raise ValueError("Wrong pair calendar")
        row = {}
        for typ, name in [("common", "pair_common"), ("reference_hits", "pair_fixed")]:
            for k, kind in enumerate(["stale", "retained"]):
                source = measured if typ == "common" else measured[typ]
                v = influence(start, data[name][ok, k])
                if (
                    abs(v["change"] - source[kind]["change"]) > 1e-10
                    or v["eligible"] != source[kind]["eligible"]
                ):
                    raise ValueError("Published comparison and counts differ")
                row.setdefault(typ, {})[kind] = v
        diff = fields[:, 0, 2] - fields[:, 0, 1]
        top = []
        for i in np.argsort(-diff, kind="stable")[:3]:
            if diff[i] <= 0:
                break
            top.append(
                {
                    "end": instant(int(data["pair_valid"][ok][i])).isoformat(),
                    "lead": int(data["pair_base"][ok][i]),
                    "site": str(data["pair_site"][ok][i]),
                    "cleared": fields[i, 0].astype(int).tolist(),
                    "continuing": fields[i, 1].astype(int).tolist(),
                }
            )
        row["largest_increases"] = top
        response[key] = row
    return response


def audit(root: Path, name: str, receipts: dict) -> dict:
    if set(receipts) != set(BASELINE):
        raise ValueError("Need all three development reports")
    if name == "centered" and receipts != BASELINE:
        raise ValueError("Changed comparison")
    result = {"name": name, "reports": receipts, "code": digest(Path(__file__))}
    for g, pin in receipts.items():
        folder = window_maps.folder(root, g, name)
        timing = g == "triplets"
        if timing:
            folder = folder / "timing"
        report = archive.read(folder / "report.json", pin)
        data = (
            trio_score.join(folder, report["files"])
            if timing
            else verification.join(folder / "verification", report["files"])
        )
        result[g] = summarize(data, report)
        if timing:
            previous = cases.load(root, "fit", satellite.PLANS["fit"])
            away = trio_score.separate(data, np.asarray(cases.launches(previous)))
            result["separated"] = summarize(away, report["separate"])
    return result


def run(root: Path, name: str, pins: list[str] | None) -> None:
    if (pins is None) != (name == "centered"):
        raise ValueError("Supply three verification receipts for a new forecast")
    result = audit(
        root, name, dict(zip(BASELINE, pins, strict=True)) if pins else BASELINE
    )
    out = root / "unified" / "timing-stability"
    out.mkdir(exist_ok=True)
    LOG.info(
        "Two-hour removal ranges %s",
        {
            g: result[g]["two_hour20"]["common"]["stale"]["omit_one"]
            for g in (*BASELINE, "separated")
        },
    )
    LOG.info("Influence %s", freeze(out / (name + ".json"), result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--name", default="centered")
    ap.add_argument("--verified", nargs=3, metavar=("EXTRA", "FIT", "TRIPLETS"))
    a = ap.parse_args()
    run(a.root, a.name, a.verified)
