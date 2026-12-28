"""Record the development-only decision before an independent radar trial.

This command cannot issue forecasts, download observations or control a public
release. It binds one explicit decision to the checked 2024 and 2025
receipts. The supplementary .90 screen can stop the trial and cannot promote
a failed training arm.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    blind_run,
    blind_score,
    daily_rescore,
    dry_diagnosis,
    polar_daily,
    polar_rescore,
    window_maps,
)

LOG = logging.getLogger(__name__)
DAILY_INPUTS = "433334655c9816ad1c4f00a3e91daae3bb851c302ca01f78418472c0c1b27782"
CPU = {
    "extra": "908c18b7886c9b37a6137e9a9f1307d32a32f724dee41c5cb5664db7cad5f2ec",
    "fit": "1b8e54de1e91d13ea29d04a1e2b190b6bdf894768a92a0f02a9685c2da9345e0",
}
LABEL90 = {
    "extra": "ff1ca55fed6186ea73b3fa4485992e3e8d2a118d2fd4815cb98abdc3cd0a5bd5",
    "fit": "6a4edd86c71b7e7b631b95aacf0842d6797674daaf0331e9b8878272767c5368",
}
SENSITIVITY = {
    "extra": "b6a931895c050a78bb7529218e7a8c819252ef7c8d2e5934fa59a79aa821fea8",
    "fit": "450bd81ce5f1761253b0654cb187e1222a3cd544374d1b16e1a9786cd5cbea74",
}


def differences(card: dict) -> dict:
    source = card["twenty"]
    values = {k: source[k]["change"] for k in ("fss33", "far", "false_per_1000")}
    values["equal_area"] = card["equal_area20"]["change"]
    if not all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()
    ):
        raise ValueError("Missing radar evidence")
    return values


def concerns(daily: dict) -> list[str]:
    """The two daily views overlap. Never count them as two replications."""
    if set(daily) != {"all", "separate"}:
        raise ValueError("Need the complete and separated daily calendars")
    scores = {key: differences(d["rho90"]) for key, d in daily.items()}
    issues = []
    for key, d in scores.items():
        if d["fss33"] <= 0 or d["equal_area"] <= 0:
            issues.append(f"{key} lost the placement gain")
        if d["false_per_1000"] > 3.0:
            issues.append(f"{key} exceeded the coverage limit")
    if all(d["far"] > 0 for d in scores.values()):
        issues.append("both daily views lost precision")
    return issues


def confirm(root: Path, g: str, radar: str) -> dict:
    """Authenticate the native screens and compare unfiltered totals exactly."""
    qc = root / "unified/qc"
    name = dry_diagnosis.CONTROL
    split = g == "triplets"
    work = window_maps.folder(root, g, name)
    folder = qc / (f"daily-rescore-{name}" if split else f"rescore-{g}-{name}")
    result = archive.read(folder / "report.json", radar)
    policy = archive.read(folder / "method.json", result["signature"])
    record = archive.read(
        (work / "timing" if split else work) / "report.json", blind_run.DEVELOPMENT[g]
    )
    if split:
        if (
            policy["original"] != polar_daily.ORIGINAL
            or policy["inventory"] != DAILY_INPUTS
            or policy["forecast"]["maps"] != dry_diagnosis.PINS[g]
            or policy["source"] != digest(Path(daily_rescore.__file__))
        ):
            raise ValueError("Unexpected daily method")
        views = result["late20"]
        for key, n in (("all", 4840), ("separate", 2334)):
            original = record if key == "all" else record[key]
            blind_run.passed(original)
            polar_rescore.verify(original, views[key], None)
            if views[key]["rho90"]["frames"] != n:
                raise ValueError("Unmatched daily sample")
    else:
        if (
            policy["group"] != g
            or policy["report"] != blind_run.DEVELOPMENT[g]
            or policy["maps"] != dry_diagnosis.PINS[g]
            or policy["source"] != digest(Path(polar_rescore.__file__))
        ):
            raise ValueError("Unexpected launch method")
        views = {"all": result["late20"]}
        polar_rescore.verify(record, views["all"], None)
    return views


def decide(root: Path, daily: str, record: str) -> str:
    """Freeze an explicit decision after all evidence checks pass."""
    if record not in ("reject", "independent check"):
        raise ValueError("No deployment decision is permitted here")
    with blind_run.exclusive(blind_run.folder(root)):
        blind_run.require_blind(root)
        if (blind_run.folder(root) / "method.json").exists() or any(
            blind_run.folder(root).glob("*.npz")
        ):
            raise ValueError("Independent forecasts must follow development close")
        blind_run.development(root)
        other = {}
        measures = {}
        for g, pin in CPU.items():
            item = archive.read(
                window_maps.folder(root, g, "label90") / "report.json", LABEL90[g]
            )
            other[g] = item["summary"]["failed"]
            if (
                "primary" not in other[g]
                or item["summary"]["checks"]["primary"] is not False
            ):
                raise ValueError("Revisit training-arm decision")
            measures[g] = differences(confirm(root, g, SENSITIVITY[g])["all"]["rho90"])
            blind_score.replay(root, g, pin)
        views = confirm(root, "triplets", daily)
        reasons = concerns(views)
        if reasons and record != "reject":
            raise ValueError(f"Preserve the independent set: {reasons}")
        for key, d in views.items():
            measures["daily_" + key] = differences(d["rho90"])
        blind_run.require_blind(root)
        return freeze(
            root / "unified/selection-20261228.json",
            {
                "name": dry_diagnosis.CONTROL,
                "reference": "r29a",
                "maps": dry_diagnosis.PINS["triplets"],
                "daily": polar_daily.ORIGINAL,
                "decision": record,
                "locked": True,
                "comparison_only": True,
                "development": blind_run.DEVELOPMENT,
                "cpu": CPU,
                "label90": LABEL90,
                "label90_failed": other,
                "sensitivity": SENSITIVITY,
                "daily_qc": daily,
                "rho90_changes": measures,
                "concerns": reasons,
                "qualified_for_release": False,
                "code": digest(Path(__file__)),
            },
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("daily")
    parser.add_argument(
        "--record", required=True, choices=("reject", "independent check")
    )
    LOG.info("Development decision %s", decide(**vars(parser.parse_args())))
