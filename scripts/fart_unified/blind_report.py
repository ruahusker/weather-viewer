"""Build a private offline review from a completed independent recount."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, evidence, recount, review
from scripts.fart_unified import blind_quality, blind_review, blind_run, trial_decision

LOG = logging.getLogger(__name__)


def load(root: Path, pin: str, rehearsal: bool) -> tuple[Path, dict]:
    base = root / "unified"
    directory = base / "portable-pairs-v3/fit" if rehearsal else blind_run.folder(root)
    dest = base / "qc/illustrations-fit" if rehearsal else directory / "review"
    meta = archive.read(dest / "examples.json", pin)
    audit = archive.read(dest / "recount.json", meta["recount"])
    if (
        audit["independent"] is not (not rehearsal)
        or audit["report"] != meta["report"]
        or meta["selector"] != digest(Path(evidence.__file__))
        or audit["arithmetic"] != digest(Path(recount.__file__))
        or audit["reader"] != digest(Path(blind_review.__file__))
    ):
        raise ValueError("Recount binding or reader changed")
    item = archive.read(directory / "report.json", meta["report"])
    a = audit["verified"]["main"]
    if rehearsal:
        if meta["report"] != trial_decision.CPU["fit"]:
            raise ValueError("Unrecognized rehearsal")
        arm = item
        reduced = None
    else:
        if (
            item.get("independent") is not True
            or len(item["files"]) != 30
            or not all(blind_quality.complete(item[k]) for k in ("main", "sensitivity"))
            or a["forecasts"] != 10080
            or audit["verified"]["sensitivity"]["forecasts"] != 9588
            or audit["verified"]["sensitivity"]["measured_frames"]
            != item["sensitivity_frames"]
        ):
            raise ValueError("Incomplete independent evidence")
        arm = item["main"]
        sensitivity = item["sensitivity"]
        reduced = {
            "count": item["sensitivity_frames"],
            "failed": sensitivity["summary"]["failed"],
            "late": sensitivity["late"]["thresholds"]["20"],
        }
    if (
        set(a["days"]) != set(item["files"])
        or a["measured_frames"] != arm["earlier"]["frames"] + arm["late"]["frames"]
        or any(
            a[k]["hits"] != arm[k]["thresholds"]["20"]["counts"]["hit"]
            for k in ("earlier", "late")
        )
    ):
        raise ValueError("Unmatched illustration calendar")
    data = review.assemble(meta, dest / "examples.npz", arm, a, not rehearsal, {})
    data.update(regional=True, reduced=reduced, nominal=a["forecasts"])
    return dest, data


def render(root: Path, pin: str, rehearsal: bool = False) -> str:
    folder, data = load(root, pin, rehearsal)
    output = review.write(folder, data)
    return freeze(
        folder / "review.json",
        {
            "examples": pin,
            "file": digest(output),
            "view": digest(Path(__file__)),
            "encoder": digest(Path(review.__file__)),
            "template": digest(review.TEMPLATE),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--rehearsal", action="store_true")
    LOG.info("Review %s", render(**vars(p.parse_args())))
