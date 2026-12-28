"""Export only fully scored and frozen independent forecasts for comparison.

Require the original paired FART decision and both independent evaluations.
No external model or external archive is read here. Each exported field
reproduces the measured, observed, predicted and hit totals at 20 dBZ.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_scorecard import cases, daily_export
from scripts.fart_scorecard import held_schedule as plan
from scripts.fart_storm import archive
from scripts.fart_unified import blind_quality, blind_run, blind_score, portable_pairs
from scripts.fart_unified import storm_daily_frames as source

LOG = logging.getLogger(__name__)


def authorization(root: Path, out: Path, official: str) -> tuple:
    plan.check_path(out)
    if out.resolve().parent.parent != root.resolve().parent.parent:
        raise ValueError("Separate verification workspace required")
    # Fail before loading any truth if either official score is unavailable.
    d = blind_run.folder(root)
    decision = archive.read(root / "unified/selection-20261228.json", plan.CHOICE)
    recipe = archive.read(d / "method.json", plan.RECIPE)
    if (
        decision["decision"] != "independent check"
        or decision["locked"] is not True
        or decision["comparison_only"] is not True
        or decision["reference"] != "r29a"
        or decision["name"] != plan.NAME
        or recipe["name"] != plan.NAME
        or recipe["choice"] != plan.CHOICE
    ):
        raise ValueError("Unrecognized candidate")
    published, info, rec, obs, lock = blind_quality.check(root, official)
    if rec["method"] != plan.RECIPE or lock["method"] != plan.RECIPE:
        raise ValueError("Different forecast method")
    return published, info, rec, obs


def launch(row, y: np.ndarray, z, retained: set) -> tuple[list, dict]:
    """Check row identity against official scores before any subsampling."""
    t = int(row.t)
    nd = len(row.s)
    if nd % 3 or y.shape != (nd, 128, 128) or np.isinf(y).any():
        raise ValueError("Bad observation dimensions")
    use = np.isfinite(y).any(axis=(1, 2))
    offsets = np.arange(nd) % 3
    if (
        not np.array_equal(z["site"], row.s[use])
        or not np.array_equal(z["base"], row.h[use])
        or not np.array_equal(z["offset"], offsets[use])
        or not np.array_equal(z["valid"], t + row.h[use])
        or not np.array_equal(z["start"], np.full(use.sum(), t))
    ):
        raise ValueError("Changed forecast order, site or valid time")
    counts = z["scores"][:, :, 1, :4]
    if counts.shape != (int(use.sum()), 2, 4):
        raise ValueError("Incomplete counts")
    rows = []
    hours = defaultdict(list)
    k = 0
    for i in range(nd):
        site, h = str(row.s[i]), int(row.h[i])
        base = h - int(offsets[i])
        kept = (site, t, base) in retained
        measured = bool(use[i])
        if h >= 13 and cases.scheduled(t, h):
            rows.append((site, t, h, kept, measured))
            if measured:
                maps = np.stack((row.b[i], row.m[i]))
                source.checked(y[i], maps, counts[k])
                hours[h].append(
                    source.Frame(t, h, site, t + base + 2, kept, y[i], maps, counts[k])
                )
        k += int(measured)
    return rows, dict(hours)


def export(root: Path, out: Path, official: str) -> str:
    published, info, rec, obs = authorization(root, out, official)
    d = blind_run.folder(root)
    retained = set(map(tuple, blind_run.selected(root, info)))
    verdict = {k: published[k]["summary"]["failed"] for k in ("main", "sensitivity")}
    loc = out / "cases"
    loc.mkdir(exist_ok=True, parents=True)
    proof = freeze(
        out / "selection.json",
        {
            "official": official,
            "failed": verdict,
            "choice": plan.CHOICE,
            "recipe": plan.RECIPE,
            "name": plan.NAME,
            "reference": "r29a",
            "independent": True,
            "comparison_only": True,
            "export": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    daily_export,
                    source,
                    cases,
                    plan,
                    portable_pairs,
                    blind_quality,
                    blind_score,
                    blind_run,
                )
            },
        },
    )
    schedule = []
    files = {}
    for issue, pin in sorted(rec["files"].items()):
        t = int(issue)
        row, _ = portable_pairs.read_pair(d / f"{t}.npz", pin, info, t, rec["method"])
        y = blind_score.observations(blind_score.reserve(root) / "labels", obs, info, t)
        p = d / "verification" / f"{t}.npz"
        saved = published["files"][issue]
        if (
            p.is_symlink()
            or digest(p) != saved["sha"]
            or saved["issue"] != t
            or saved["signature"] != published["signature"]
        ):
            raise ValueError("Unverified score archive")
        with np.load(p, allow_pickle=False) as z:
            rows, hours = launch(row, y, z, retained)
        schedule.extend(rows)
        for h, frames in hours.items():
            key = f"{t}-{h:02d}.npz"
            files[key] = daily_export.put(loc / key, daily_export.arrays(frames, proof))
    measured, expected = plan.summarize(schedule)
    if set(files) != set(expected):
        raise ValueError("Incomplete independent comparison")
    return freeze(
        loc / "receipt.json",
        {
            "selection": proof,
            "files": files,
            "measured": measured,
            "schedule": sorted(schedule),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("official")
    LOG.info("Export receipt %s", export(**vars(p.parse_args())))
