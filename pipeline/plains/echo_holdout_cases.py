"""Reconstruct FART at the reserved launch hours without changing the training archive."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import echo_environment, echo_examples, storm_cases, storm_features
from . import echo_holdout as plan
from .archive import catalog
from .coverage import EXTENDED, HORIZON, NATIONAL, ROOT
from .interpolation import matrix
from .local_bias import locations
from .network import FIELDS
from .records import coordinates
from .storm_cases import sha

LOG = logging.getLogger(__name__)
CONTEXT = plan.HERE / "atmosphere.npz"
FEATURES = plan.HERE / f"environment-v{echo_environment.VERSION}"
SATELLITE = plan.HERE / "abi"


def evidence(sample: str = plan.SAMPLE) -> dict:
    """Independently tie the alternate forecast archive to the original parent."""
    with np.load(plan.folder(sample) / CONTEXT.name) as z:
        proof = json.loads(str(z["proof"]))
        if (
            proof["parent_context"] != sha(storm_cases.CONTEXT)
            or proof["calendar"] != plan.verify_calendar(sample)
            or not np.array_equal(z["design"], plan.schedule(sample))
            or proof["base"] != sha(ROOT / "releases/fart-conus-v2a/manifest.json")
            or proof["selection"]
            or proof["trained_until"] > proof["start"]
            or proof["start"] > int(z["design"][:, 1].min())
            or proof["end"] <= int(z["design"][:, 1:].sum(1).max())
        ):
            raise ValueError("Ineligible alternate replay")
    return proof


def atmosphere() -> None:
    """Use the same independent replay network and launch-only station inputs."""
    from .reforecast import Replay
    from .storm_atmosphere import produce

    if not NATIONAL or EXTENDED or HORIZON != 60:
        raise ValueError("Use the national FART training geometry and original horizon")
    if CONTEXT.exists():
        evidence()
        return
    design = plan.schedule()
    replay = Replay(ROOT / "training/blend/test_replay", independent=True)
    weights = ROOT / "releases/fart-conus-v2a"
    with np.load(storm_cases.CONTEXT) as old:
        meta = json.loads(str(old["meta"]))[-1]
        if (
            meta["stage"] != "test"
            or not np.array_equal(replay.ids, old["ids"])
            or tuple(old["fields"]) != FIELDS
            or any(meta[k] != replay.meta[k] for k in meta if k != "stage")
            or np.isin(design[:, 1], old["design"][:, 1]).any()
            or design[:, 1].min() < replay.start
            or design[:, 1:].sum(1).max() >= replay.end
        ):
            raise ValueError("Overlapping or incomplete holdout forecast schedule")
    balloons = coordinates(catalog()["balloons"])
    air = np.full((len(design), len(balloons), 8, 5), np.nan, np.float32)
    weather = np.full((len(design), 2, len(replay.ids), len(FIELDS)), np.nan, np.float16)
    produce(design, np.arange(len(design)), replay, weights, weather, air)
    if not np.isfinite(weather).all() or not np.isfinite(air).all():
        raise ValueError("Incomplete alternate station forecast")
    proof = {
        "parent_context": sha(storm_cases.CONTEXT),
        "base": sha(weights / "manifest.json"),
        "calendar": plan.verify_calendar(),
        **{k: meta[k] for k in ("start", "end", "trained_until", "selection")},
    }
    tmp = CONTEXT.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            design=design,
            proof=json.dumps(proof),
            ids=replay.ids,
            balloons=balloons,
            weather=weather,
            aloft=air,
        )
    tmp.replace(CONTEXT)
    LOG.info("Verified %d station forecasts %s", len(design), evidence())


def source(rank: int, day: int, sample: str = plan.SAMPLE) -> Path:
    return plan.directory(rank, sample) / f"cases-{storm_features.VERSION}" / f"{day}.npz"


def sources(day: int, sample: str = plan.SAMPLE) -> list[Path]:
    members = 6 if sample == "v1" else 4
    return [p for k in range(members) if (p := source(k, day, sample)).is_file()]


def radar(rank: int) -> None:
    """Use identical radar history and coverage checks at each reserved site."""
    if not NATIONAL or EXTENDED:
        raise ValueError("Use the national training station geometry")
    evidence()
    base = plan.directory(rank)
    chosen = [(str(d), t, h, s[rank]) for d, t, h, s in plan.calendar()]
    if json.loads((base / "calendar.json").read_bytes()) != [list(row) for row in chosen]:
        raise ValueError("Unexpected holdout radar roster")
    signature = sha(CONTEXT)
    ids, points = locations()
    with np.load(CONTEXT) as data:
        if not np.array_equal(data["ids"], ids):
            raise ValueError("Changed station catalog")
        aloft = matrix(data["balloons"], points, k=13, softness=1.15)
        air, weather, design = data["aloft"], data["weather"], data["design"]
    n = 0
    for k, (day, issue, lead) in enumerate(design):
        path = base / "volume" / f"{day}.npz"
        if not path.exists():
            continue
        dest = source(rank, day)
        dest.parent.mkdir(exist_ok=True, parents=True)
        digest = sha(path)
        if dest.exists():
            with np.load(dest) as z:
                if str(z["archive"]) != digest or str(z["context"]) != signature:
                    raise ValueError("Verification inputs changed")
            continue
        profile = (aloft @ air[k].reshape(air.shape[1], -1)).reshape(-1, 8, 5)
        ctx = storm_features.atmosphere(
            int(issue), int(lead), *weather[k].astype("f"), profile, points
        )
        sample = storm_cases.example(path, day, issue, lead, points, ctx, tiles=base / "base")
        if sample["site"] != chosen[k][-1]:
            raise ValueError("Unscheduled radar target")
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                **sample,
                day=day,
                issue=issue,
                lead=lead,
                version=storm_features.VERSION,
                context=signature,
                archive=digest,
            )
        tmp.replace(dest)
        n += 1
    LOG.info("Prepared slot %d with %d new site dates", rank, n)


def build_case(job: tuple[int, int, int, str]) -> tuple[int, int, int]:
    return echo_examples.prepare(job, FEATURES, SATELLITE, sources(job[0]))


def build(workers: int) -> None:
    if not EXTENDED or not 1 <= workers <= 4:
        raise ValueError("Use the continental grid and one to four readers")
    evidence()
    FEATURES.mkdir(exist_ok=True)
    signature = sha(CONTEXT)
    jobs = [(int(day), int(issue), int(h), signature) for day, issue, h in plan.schedule()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = pixels = 0
        for n, (_, sites, rows) in enumerate(pool.map(build_case, jobs), 1):
            count += sites
            pixels += rows
            if n % 25 == 0 or n == len(jobs):
                LOG.info(
                    "Evaluation inputs %d/%d, %d site dates, %d cells", n, len(jobs), count, pixels
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("atmosphere", "radar", "prepare"))
    parser.add_argument("--slot", type=int)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    if args.action == "atmosphere":
        atmosphere()
    elif args.action == "radar":
        radar(args.slot)
    else:
        build(args.workers)
