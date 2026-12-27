"""Create a restartable record of the issue-time weather forecasts.

The design reads scan time and station metadata only. All matched sites at the
same valid hour share one station calculation. No radar values enter this step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.archive import ROOT
from pipeline.plains.observations import instant
from scripts.fart_moisture.forecasts import PINS, Frozen, Inputs, sha

LOG = logging.getLogger(__name__)
RADAR = ROOT / "storm_growth"
WINDOW = 12
LEADS = (13, 24, 36, 48, 60)
YEARS = range(2020, 2027)
DESIGN = 1


def pick(valid: int, leads: tuple[int, ...]) -> int:
    key = hashlib.sha256(f"water1-{valid}".encode()).digest()
    return leads[int.from_bytes(key[:4], "little") % len(leads)]


def roster(group: str) -> list[dict]:
    """One forecast per valid hour in training and replication, five in dev and test."""
    if group == "replication":
        paths = sorted(RADAR.glob("echo-audit-v2[ab]/site-*/volume/*.npz"))
    else:
        paths = sorted(RADAR.glob("v1/*.npz")) + sorted(
            RADAR.glob("spatial-v1/*/site-*/volume/*.npz")
        )
    samples = defaultdict(list)
    seen = set()
    for file in paths:
        with np.load(file, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        initial = datetime.fromisoformat(meta["issue"])
        valid = int(initial.timestamp() // 3600) + int(meta["lead"])
        when = instant(valid)
        center = datetime.fromisoformat(meta["outcome"]["start"])
        end = datetime.fromisoformat(meta["outcome"]["end"])
        if not (
            center <= end
            and abs((center + (end - center) / 2 - when).total_seconds()) <= 420
        ):
            raise ValueError(f"Misaligned scan {file}")
        if (
            when.year not in YEARS
            or when.timetuple().tm_yday < 6
            or (when.month, when.day) > (12, 15)
        ):
            continue
        key = (valid, meta["site"])
        if key in seen:
            continue
        seen.add(key)
        samples[valid].append(
            {
                "site": meta["site"],
                "path": str(file.relative_to(RADAR)),
                "scan": meta["outcome"]["sha256"],
            }
        )
    jobs = []
    for valid, sites in sorted(samples.items()):
        year = instant(valid).year
        if group == "replication":
            leads = (pick(valid, (15, 18, 21, 27, 30, 33, 39, 42, 45, 51, 54, 57)),)
        elif year <= 2024:
            leads = (pick(valid, (13, 18, 24, 30, 36, 42, 48, 54, 60)),)
        else:
            leads = LEADS
        for lead in leads:
            jobs.append(
                {
                    "year": year,
                    "valid": valid,
                    "issue": valid - lead,
                    "lead": lead,
                    "sites": sites,
                    "key": f"{valid - lead}-{lead:02d}",
                }
            )
    return jobs


def create(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    primary = set()
    for group in ("main", "replication"):
        file = root / f"{group}.json"
        if file.exists():
            raise FileExistsError(file)
        items = roster(group)
        if group == "main":
            primary = {j["valid"] for j in items}
        else:
            items = [j for j in items if j["valid"] not in primary]
        if not items:
            raise ValueError("No historical cases")
        for year in YEARS:
            subset = [j for j in items if j["year"] == year]
            if subset:
                LOG.info(
                    "%s %d %d issues %d targets",
                    group,
                    year,
                    len(subset),
                    sum(len(j["sites"]) for j in subset),
                )
        meta = {
            "version": DESIGN,
            "group": group,
            "manifest": {p.name: s for p, s in PINS.items()},
            "cases": items,
        }
        file.write_text(json.dumps(meta, indent=1))
        LOG.info("Frozen %s %s", file, sha(file))
    a, b = [
        json.loads((root / f"{s}.json").read_bytes())["cases"]
        for s in ("main", "replication")
    ]
    if {j["valid"] for j in a} & {j["valid"] for j in b}:
        raise ValueError("The replication needs disjoint valid hours")


def cases(root: Path, group: str, year: int) -> list[dict]:
    plan = json.loads((root / f"{group}.json").read_bytes())
    if plan["version"] != DESIGN or plan["manifest"] != {
        p.name: s for p, s in PINS.items()
    }:
        raise ValueError("Mismatched release or design")
    return [j for j in plan["cases"] if j["year"] == year]


def leads(lead: int) -> np.ndarray:
    return np.r_[0, np.arange(lead - WINDOW + 1, lead + 1)]


def generate(root: Path, jobs: list[dict], engine: Frozen, batch_size: int) -> None:
    target = root / "stations"
    target.mkdir(exist_ok=True)
    missing = [j for j in jobs if not (target / f"{j['key']}.npz").exists()]
    if not missing:
        return
    data = Inputs(min(j["issue"] for j in missing), max(j["issue"] for j in missing))
    start = time.monotonic()
    count = 0
    for h in sorted({j["lead"] for j in missing}):
        same = [j for j in missing if j["lead"] == h]
        for i in range(0, len(same), batch_size):
            chunk = same[i : i + batch_size]
            hours = np.array([j["issue"] for j in chunk])
            times = leads(h)
            sf, raw, blend = engine.predict(data, hours, times)
            for k, j in enumerate(chunk):
                dest = target / f"{j['key']}.npz"
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f,
                        issue=hours[k],
                        times=times,
                        surface=sf[k],
                        anchors=raw[k],
                        air=blend[k],
                        spread=engine.spread[k],
                        design=DESIGN,
                    )
                dest.with_suffix(".part").replace(dest)
            count += len(chunk)
            if i % (batch_size * 12) == 0 or i + batch_size >= len(same):
                elapsed = time.monotonic() - start
                LOG.info(
                    "%d F%02d %d/%d launches in %.1fs, %.3fs each",
                    jobs[0]["year"],
                    h,
                    count,
                    len(missing),
                    elapsed,
                    elapsed / count,
                )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--years", nargs="+", type=int, default=[])
    p.add_argument("--group", choices=["main", "replication"], default="main")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.plan:
        create(a.root)
    if a.years:
        model = Frozen(a.device)
        for year in a.years:
            generate(a.root, cases(a.root, a.group, year), model, a.batch)


if __name__ == "__main__":
    main()
