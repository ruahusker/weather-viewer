"""One-way export of scored 2025 daily maps for an after-decision benchmark.

A signed FART-only decision must already exist. Never read external model
fields here. Export every scheduled horizon with measured radar, including
quiet scenes. The comparison runs separately, outside the learning workspace.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center
from scripts.fart_scorecard import cases
from scripts.fart_storm import archive
from scripts.fart_unified import polar_daily, window_maps
from scripts.fart_unified import storm_daily_frames as source

LOG = logging.getLogger(__name__)


def decision(root: Path, sha: str) -> dict:
    verdict = archive.read(root / "unified/selection-20261228.json", sha)
    if (
        verdict["name"] not in polar_daily.ARMS
        or verdict["reference"] != "r29a"
        or verdict["locked"] is not True
        or verdict["comparison_only"] is not True
        or verdict["decision"]
        not in ("reject", "independent check", "operational review")
    ):
        raise ValueError("Require a completed FART-only decision")
    loc = window_maps.folder(root, "triplets", verdict["name"])
    result = archive.read(loc / "timing/report.json", verdict["daily"])
    if (
        result["summary"]["failed"]
        or result["separate"]["summary"]["failed"]
        or result["late"]["frames"] != 4840
        or result["earlier"]["frames"] != 3647
    ):
        raise ValueError("Require both daily development checks")
    return verdict


def check(root: Path, out: Path) -> None:
    if (
        out.resolve().name != "late"
        or out.resolve().parent.name != "fart-scorecard-20261228"
        or out.resolve().parent.parent != root.resolve().parent.parent
        or out.absolute() != out.resolve()
        or (out / "cases").is_symlink()
    ):
        raise ValueError("Require the separate comparison workspace")


def arrays(rows: list[source.Frame], proof: str) -> dict:
    f = rows[0]
    if (
        len({r.site for r in rows}) != len(rows)
        or any((r.issue, r.lead) != (f.issue, f.lead) for r in rows)
        or f.lead < 13
        or not cases.scheduled(f.issue, f.lead)
    ):
        raise ValueError("Unexpected site or forecast time")
    return {
        "method": proof,
        "time": f.issue,
        "lead": f.lead,
        "centers": np.array([center(r.site) for r in rows]),
        "site": np.asarray([r.site for r in rows]),
        "radar": np.stack([r.y for r in rows]),
        "forecasts": np.stack([r.maps for r in rows]),
        "counts": np.stack([r.counts for r in rows]),
    }


def put(p: Path, values: dict) -> str:
    if p.is_symlink() or p.with_suffix(".part").is_symlink():
        raise ValueError("No linked output")
    if not p.exists():
        with p.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **values)
        p.with_suffix(".part").replace(p)
    with np.load(p, allow_pickle=False) as z:
        if set(z) != set(values) or any(
            not np.array_equal(z[k], v, equal_nan=k == "radar")
            for k, v in values.items()
        ):
            raise ValueError("Changed export")
    return digest(p)


def export(root: Path, out: Path, sha: str) -> str:
    check(root, out)
    choice = decision(root, sha)
    loc = out / "cases"
    loc.mkdir(exist_ok=True, parents=True)
    if (out / "selection.json").is_symlink() or (loc / "receipt.json").is_symlink():
        raise ValueError("Invalid output")
    proof = freeze(
        out / "selection.json",
        {
            "verdict": choice,
            "decision": sha,
            "export": digest(Path(__file__)),
            "sources": {m.__name__: digest(Path(m.__file__)) for m in (source, cases)},
        },
    )
    files = {}
    samples = [0, 0, 0]
    issued = 0
    frames = source.frames(root, choice["name"], choice["maps"], choice["daily"])
    for t, batch in groupby(frames, key=lambda r: r.issue):
        hours = defaultdict(list)
        for row in batch:
            h = row.lead
            if cases.scheduled(t, h):
                hours[h].append(row)
        issued += bool(hours)
        for h, rows in hours.items():
            name = f"{t}-{h:02d}.npz"
            if name in files:
                raise ValueError("Non-contiguous issue")
            files[name] = put(loc / name, arrays(rows, proof))
            samples[int(h >= 19) + int(h >= 36)] += len(rows)
    if issued != 126 or len(files) != 508 or samples != [449, 1104, 902]:
        raise ValueError("Unmatched daily calendar")
    return freeze(
        loc / "receipt.json",
        {"selection": proof, "files": files, "frames": samples, "issues": issued},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("sha")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("Daily export %s", export(**vars(parser.parse_args())))
