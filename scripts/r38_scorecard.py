"""Export a small, read-only r38 radar scorecard for the California replay.

Only consumes completed radar verification reports. Model image references
and the atmospheric predictor path are intentionally outside this exporter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from scripts.r38_gate import compare

SAMPLES = (
    (
        "final",
        "r38Final",
        2026,
        103,
        {f"202612{day}00" for day in (17, 25, 27, 29, 31)},
    ),
    ("primary", "harborNative", 2025, 104, {"2025010312"}),
    ("alternate", "harborClock", 2025, 75, {"2025092218"}),
    (
        "survival",
        "survivalFinal",
        2026,
        81,
        {f"202612{day}00" for day in (24, 26, 28, 30)},
    ),
    ("survivalPrimary", "survivalNative", 2025, 104, {"2025010312"}),
    ("survivalAlternate", "survivalClock", 2025, 75, {"2025092218"}),
)
PERIODS = ("early", "middle", "late", "total")
SITES = ("LGX", "BHX", "MUX", "VBX", "NKX")
MEASURES = (
    "fss15",
    "fss33",
    "fss81",
    "detection",
    "far",
    "far_clear",
    "false_per_1000",
    "trail",
    "gap_filled",
    "onset",
    "centered_fss33",
    "equal_fss33",
    "coverage",
    "frequency",
)
INTENSITIES = ("5", "20", "35", "45")


def band(row: dict) -> dict:
    """Keep common denominators and whole-launch uncertainty where measured."""
    out = {}
    for intensity in INTENSITIES:
        event = row[intensity]
        data = {"events": int(event["events"][0]), "valid": int(event["valid"][0])}
        if (
            event["valid"] != [data["valid"]] * 3
            or event["events"] != [data["events"]] * 3
        ):
            raise ValueError("Unpaired observations")
        for k in MEASURES:
            if len(event[k]) != 3:
                raise ValueError("Expected three paired forecasts")
            data[k] = event[k]
        if "change_ci95" in event:
            data["ci"] = event["change_ci95"]["fss33"]
        out[intensity] = data
    return out


def sample(path: Path, arm: str, year: int, n: int, absent: set[str]) -> dict:
    raw = path.read_bytes()
    report = json.loads(raw)
    gate = compare(report)
    if (
        gate["arms"] != ["r36c", "r37", arm]
        or gate["year"] != str(year)
        or gate["n"] != n
        or set(gate["missing"]) != absent
        or set(report["origins"]).intersection(absent)
        or set(report["sites"]) != set(SITES)
        or report["settings"] != {"direct": arm}
    ):
        raise ValueError(f"Unexpected verification sample in {path}")
    subgroups = {key: report[key] for key in ("all", "calendar", "near", "low")}
    subgroups.update(report["sites"])
    return {
        "n": n,
        "year": year,
        "excluded": sorted(absent),
        "failed": gate["failed"],
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "starts": report["origins"],
        "groups": {
            key: {
                "n": group.get("n", n),
                **{p: band(group[p]) for p in PERIODS},
            }
            for key, group in subgroups.items()
        },
        "hours": {
            i: [report["hours"][str(h)][i]["fss33"] for h in range(1, 19)]
            for i in INTENSITIES
        },
    }


def clocks(stamps: list[str]) -> set[int]:
    """Every verification and launch hour, including the preceding radar scan."""
    result = set()
    for stamp in stamps:
        issue = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
        result.update(int(issue.timestamp()) // 3600 + h for h in range(-1, 19))
    return result


def case_frame(row: dict, stats: dict) -> dict:
    """Verify the independent point count before exposing a case annotation."""
    n = int(row["observed"])
    size = int(row["box"])
    counts = row["20"]
    observed = int(counts["covered_measured"])
    forecasts = counts["covered_forecast"]
    if (
        not 0 < n <= size
        or len(forecasts) != 3
        or any(not 0 <= x <= n for x in [observed, *forecasts])
        or [n] * 3 != stats["valid"]
        or [observed] * 3 != stats["events"]
        or forecasts != stats["forecasts"]
    ):
        raise ValueError("Unequal California case sample")
    return {
        "valid": n,
        "size": size,
        "observed": observed,
        "r36c": forecasts[0],
        "r37": forecasts[1],
        "r38": forecasts[2],
        "hits": stats["hits"][2],
    }


def cases(root: Path, dest: Path) -> None:
    """A separate export for hourly radar annotations in the Pacific viewer."""
    output = {}
    for group in ("replays", "current", "midnight", "one"):
        entries = json.loads((root / "browser" / (group + ".json")).read_text())
        if isinstance(entries, dict):
            entries = entries["experiments"]
        for entry in entries:
            name = entry["folder"]
            issue = json.loads((root / "motion" / name / "case.json").read_text())
            src = root / "case" / issue["candidate"]
            reports = sorted(src.glob("observed-f??.json"))
            if not reports:
                continue
            report = json.loads(reports[-1].read_text())
            if (
                report["issue"]
                != datetime.fromisoformat(issue["issue"]).strftime("%Y%m%d%H")
                or report["arms"] != ["r36c", "r37", "r38"]
                or [z["hour"] for z in report["coverage"]]
                != list(range(1, report["last"] + 1))
                or report["last"] > issue["last"]
            ):
                raise ValueError(f"Unexpected case report for {name}")
            frames = {
                row["hour"]: case_frame(row, report["box"][f"F{row['hour']:02}"]["20"])
                for row in report["coverage"]
            }
            output[name] = {"issue": report["issue"], "frames": frames}
    dest.write_text(json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")


def export(root: Path, dest: Path) -> None:
    data = {
        tag: sample(root / arm / str(year) / "report.json", arm, year, n, missing)
        for tag, arm, year, n, missing in SAMPLES
    }
    if clocks(data["survival"]["starts"]) & clocks(data["final"]["starts"]):
        raise ValueError("Overlapping 2026 evaluation clocks")
    for first, second in (
        ("primary", "survivalPrimary"),
        ("alternate", "survivalAlternate"),
    ):
        if data[first]["starts"] != data[second]["starts"]:
            raise ValueError("Different development launch sets")
        for level in INTENSITIES:
            a, b = (data[k]["hours"][level] for k in (first, second))
            for h in range(18):
                if a[h][:2] != b[h][:2] or (level in {"35", "45"} and a[h] != b[h]):
                    raise ValueError("Changed control or protected core in development")
    dest.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--case-summary", type=Path)
    args = parser.parse_args()
    export(args.scores, args.dest)
    if args.case_summary:
        cases(args.scores.parent, args.case_summary)
