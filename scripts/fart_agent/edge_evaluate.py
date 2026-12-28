"""Compare one change to the initial radar fill against each sealed 18Z forecast.

Use the original evaluation's observations and station list. Keep the additional
comparison separate from the primary decision on storm placement.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.fart_agent import atlas, contrast, edge_issue, issue, national_maps
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as ne
from scripts.fart_agent import national_packet as n
from scripts.fart_unified.handoff_placement import placement

LOG = logging.getLogger(__name__)
INVARIANTS = ("coverage", "density", "temp_c", "dew_c", "ratio", "wet_c")
VERSIONS = ("original", "local")


def locked(home: Path, proof: str) -> None:
    s = f.check(home / "edge/sealed.json", proof)
    r = edge_issue.verify(home, s["plan"], s["issued"])
    if (
        s["original"] != edge_issue.ORIGINAL
        or not datetime.fromisoformat(r["finish"])
        < datetime.fromisoformat(s["time"])
        < n.END
    ):
        raise ValueError("Unverified sensitivity forecast")


def paired(old: dict, new: dict) -> dict:
    for key in INVARIANTS:
        if not np.array_equal(old[key], new[key]):
            raise ValueError("Changed supporting field " + key)
    summary = {}
    for key in e.RADAR:
        summary[key] = {
            str(d): [
                {
                    "original": int((x >= d).sum()),
                    "local": int((z >= d).sum()),
                    "added": int(((x < d) & (z >= d)).sum()),
                    "removed": int(((x >= d) & (z < d)).sum()),
                    "removed_weak": int(((x >= d) & (z < d) & (coverage < 0.5)).sum()),
                }
                for x, z, coverage in zip(
                    old[key], new[key], old["coverage"], strict=True
                )
            ]
            for d in e.THRESHOLDS
        }
    return summary


def preview(home: Path, proof: str) -> str:
    locked(home, proof)
    seal = ne.sealed(home, edge_issue.ORIGINAL)
    active = ne.geometry(home, seal)
    path = home / "edge"
    counts = {}
    for name in issue.ARMS:
        with (
            np.load(home / "forecast" / (name + ".npz"), allow_pickle=False) as x,
            np.load(path / (name + ".npz"), allow_pickle=False) as z,
        ):
            counts[name] = paired(x, z)
            if name == "agent":
                panels = np.stack(
                    [
                        p[i]
                        for i in (0, 3)
                        for p in (x["reflectivity"], z["reflectivity"])
                    ]
                )
    sheet = national_maps.sheet(
        "reflectivity",
        panels,
        active,
        "Same storm decisions    ·    Two ways to fill missing radar",
        [
            "F01   Original",
            "F01   Local extension",
            "F04   Original",
            "F04   Local extension",
        ],
    )
    return f.record(
        path / "preview.json",
        {
            "seal": proof,
            "counts": counts,
            "map": atlas.save(sheet, path / "comparison.png"),
            "fields_unchanged": list(INVARIANTS),
        },
    )


def compare_hour(
    y: np.ndarray, pair: np.ndarray, coverage: np.ndarray, scores: dict, h: int
) -> dict:
    """Recount both versions on the same mask and match wet areas at each threshold."""
    if (
        h not in f.HOURS
        or coverage.shape != y.shape
        or not np.isfinite(coverage).all()
        or np.any((coverage < 0) | (coverage > 1.00001))
    ):
        raise ValueError("Invalid hour or initial coverage")
    total = placement(y, pair, int(n.STAMP) + h)
    result = {}
    for d in e.THRESHOLDS:
        key = str(d)
        old, new = scores[key]
        original = (old, new)
        counts = np.array(total[key])
        if counts[0, 1, 2] != counts[1, 1, 2]:
            raise ValueError("Unmatched equal-area comparison")
        equal = {}
        for version, (raw, matched), card in zip(
            VERSIONS, counts, original, strict=True
        ):
            if e.scores(np.append(raw, card["centers"])) != card:
                raise ValueError("Inconsistent independent scores")
            equal[version] = e.scores(np.append(matched, card["centers"]))
        changed = contrast.changes(y, *pair, d)
        for category in ("hits", "false"):
            if (
                changed[category + "_added"] - changed[category + "_removed"]
                != new[category] - old[category]
            ):
                raise ValueError("Mismatch between changed and scored echoes")
        # Restrict both predictions rather than turning the other group into missing truth.
        low = np.where(coverage < 0.5, pair, -32.0)
        high = np.where(coverage >= 0.5, pair, -32.0)
        weak = contrast.changes(y, *low, d)
        strong = contrast.changes(y, *high, d)
        if any(changed[k] != weak[k] + strong[k] for k in changed):
            raise ValueError("Changes do not partition by initial radar support")
        result[key] = {
            "increment": e.incremental(old, new),
            "changes": changed,
            "equal_area": equal,
            "low_support_changes": weak,
            "high_support_changes": strong,
        }
    return result


def evaluate(
    home: Path, proof: str, preview_proof: str, report: str, hours: int, final: bool
) -> str:
    if hours not in f.HOURS or (final and hours != 4):
        raise ValueError("Different calendar")
    locked(home, proof)
    folder = "final" if final else f"through-{hours}"
    dst = home / "edge" / folder
    summary = f.check(home / "edge/preview.json", preview_proof)
    if summary["seal"] != proof:
        raise ValueError("Different preview")
    r = f.check(home / folder / "report.json", report)
    truth = home / folder / "observed.npz"
    if (
        r["issue"] != n.STAMP
        or r["hours"] != hours
        or r["revised"] != final
        or r["seal"] != edge_issue.ORIGINAL
        or r["source"] != f.hash_file(Path(ne.__file__))
        or r["valid"] != [v.isoformat() for v in n.VALID[:hours]]
        or r["verification"] != f.hash_file(truth)
    ):
        raise ValueError("Unmatched primary evaluation")
    active, old, _ = ne.forecasts(home, r["seal"], r["reference"])
    new = {"r29a": old["r29a"]}
    for name in issue.ARMS:
        with np.load(home / "edge" / (name + ".npz"), allow_pickle=False) as z:
            new[name] = {k: z[k] for k in old[name]}
    with np.load(truth, allow_pickle=False) as z:
        observations = {key: z[key] for key in e.RADAR}
        stations = ne.weather(new, {key: z[key] for key in e.SCORED}, z["cells"])
    if any(stations[k] != r["stations"][k] for k in ("temp_c", "dew_c")):
        raise ValueError("Changed control weather")
    frames = [{k: v[i] for k, v in observations.items()} for i in range(hours)]
    radar, detail = ne.radar(active, new, frames)
    increment = {}
    for key in e.RADAR:
        increment[key] = {}
        for name in issue.ARMS:
            row = {}
            before, after = r["radar"][key], radar[key]
            for h in [*map(str, range(1, hours + 1)), "pooled"]:
                if any(before[d][h]["r29a"] != after[d][h]["r29a"] for d in before):
                    raise ValueError("Changed reference")
                counts = {d: (before[d][h][name], after[d][h][name]) for d in before}
                if h == "pooled":
                    row[h] = {d: e.incremental(*values) for d, values in counts.items()}
                    continue
                i = int(h) - 1
                pair = np.stack([arms[name][key][i] for arms in (old, new)])
                row[h] = compare_hour(
                    ne.expand(active, frames[i][key]),
                    ne.expand(active, pair, -32.0),
                    ne.expand(active, old[name]["coverage"][i], 0.0),
                    counts,
                    int(h),
                )
            increment[key][name] = row
    dst.mkdir(exist_ok=True)
    return f.record(
        dst / "report.json",
        {
            "source": f.hash_file(Path(__file__)),
            "preview": preview_proof,
            "seal": proof,
            "original_report": report,
            "verification": r["verification"],
            "hours": hours,
            "revised": final,
            "radar": radar,
            "stations": stations,
            "contrast": detail,
            "increment": increment,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("proof")
    cmds = p.add_subparsers(dest="cmd", required=True)
    cmds.add_parser("preview")
    score = cmds.add_parser("score")
    score.add_argument("preview_proof")
    score.add_argument("report")
    score.add_argument("hours", type=int)
    score.add_argument("--final", action="store_true")
    args = vars(p.parse_args())
    fn = preview if args.pop("cmd") == "preview" else evaluate
    LOG.info("Receipt %s", fn(**args))
