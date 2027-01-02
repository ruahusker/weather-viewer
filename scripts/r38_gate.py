"""Compare paired native reflectivity forecasts without opening observations.

Read an existing r38_verify report only. This is a screening checklist.
Success does not authorize publishing. Inspect case animations, site,
low-pressure and time-of-day performance, intervals and runtime separately.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

LOG = logging.getLogger(__name__)
ALLOWANCE = 3.0


def compare(report: dict) -> dict:
    """Require both controls at the same issue times and on the same cells."""
    names = report["arms"]
    stamps = report["origins"]
    n = report["n"]
    if (
        names[:2] != ["r36c", "r37"]
        or len(names) != 3
        or not n
        or len(stamps) != n
        or len(set(stamps)) != n
        or n != report["all"]["n"]
        or len({s[:4] for s in stamps}) != 1
    ):
        raise ValueError("Unpaired Pacific sample")
    problems, reviews = [], []
    rows = []
    for group in ("all", "near", "low", "calendar"):
        if not report.get(group, {}).get("n"):
            reviews.append(f"{group} missing")
            continue
        for period in ("middle", "total", "early", "late"):
            primary = group == "all" and period in ("middle", "total")
            for level in ("20", "35", "45"):
                event = report[group][period][level]
                for key in ("valid", "events"):
                    if len(event[key]) != 3 or len(set(event[key])) != 1:
                        raise ValueError("Unequal radar denominators")
                for key, direction, threshold in (
                    ("fss33", 1, 0),
                    ("detection", 1, 0),
                    ("far", -1, 0),
                    ("far_clear", -1, 0),
                    ("false_per_1000", -1, ALLOWANCE),
                    ("centered_fss33", 1, 0),
                    ("equal_fss33", 1, 0),
                    ("trail", -1, 0),
                    ("gap_filled", -1, 0),
                    ("onset", 1, 0),
                ):
                    if level != "20" and key != "fss33":
                        continue
                    required = primary and key in {
                        "fss33",
                        "detection",
                        "far",
                        "far_clear",
                        "false_per_1000",
                    }
                    tag = f"{group}/{period}/{level}/{key}"
                    values = event.get(key)
                    if (
                        not values
                        or len(values) != 3
                        or any(v is None or not math.isfinite(v) for v in values)
                    ):
                        (problems if required else reviews).append(tag + " unavailable")
                        continue
                    delta = [values[2] - ref for ref in values[:2]]
                    tolerance = min(direction * d for d in delta) + threshold
                    strict = key == "fss33" and level == "20"
                    # Values in the input report are rounded to seven decimals.
                    passed = tolerance > 0 if strict else tolerance >= -1e-10
                    if not passed:
                        (problems if required else reviews).append(tag)
                    rows.append(
                        {
                            "metric": tag,
                            "paired": values,
                            "delta": delta,
                            "passed": passed,
                            "required": required,
                            "ci95": event.get("change_ci95", {}).get(key),
                        }
                    )
    return {
        "n": n,
        "year": stamps[0][:4],
        "arms": names,
        "missing": report["missing"],
        "failed": problems,
        "review": reviews,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="+")
    opt = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for f in opt.report:
        if f.name != "report.json":
            parser.error("Expected a completed verification report")
        result = compare(json.loads(f.read_text()))
        f.with_name("screen.json").write_text(
            json.dumps(result, allow_nan=False, indent=2)
        )
        LOG.info(
            "%s %d starts, required failures %s, %d review flags",
            f.parent.parent.name,
            result["n"],
            result["failed"],
            len(result["review"]),
        )


if __name__ == "__main__":
    main()
