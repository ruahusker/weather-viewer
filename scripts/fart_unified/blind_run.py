"""One private r29a/half-adjustment pair per independent launch.

Freeze the sensors, networks and protocol before issuing. Forecast workers
never load outcomes. Opening the comparison requires a complete, separately
pinned forecast inventory and two successful development replays.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import multiprocessing as mp
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import torch

from scripts.fart_analysis import calendar, winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import following_verify, samples
from scripts.fart_storm import archive, cases, legacy, radar, score
from scripts.fart_unified import blind_inputs as launch
from scripts.fart_unified import (
    check_workers,
    dry_diagnosis,
    portable_model,
    portable_score,
    verification,
)
from scripts.fart_unified import portable_pairs as pairs

LOG = logging.getLogger(__name__)
DEVELOPMENT = {
    "extra": "73cac3b2b051eeabb98bf85d0e8f4b026fc13f703f4ba641ac866b659ff510f3",
    "fit": "1b13abfce6623efba301b3af94355a75258b1644282221874ea7447d3823ed59",
    "triplets": "5d0d13da637cf7fcd1c113f84b06189752a7607534a4c1d39e66ed7cf2caa4b5",
}


def folder(root: Path) -> Path:
    return root / "unified/independent-pairs"


def require_blind(root: Path) -> None:
    for name in ("truth", "locked", "labels"):
        path = root / "storm/reserve" / name
        if path.exists() or path.is_symlink():
            raise ValueError("Forecast stage closed")


@contextmanager
def exclusive(directory: Path) -> Iterator[None]:
    """Do not allow a forecast to race a seal or a second writer."""
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def selected(root: Path, info: dict) -> list:
    rec = archive.read(root / "storm/rosters/legacy.json", score.SENSITIVITY)
    triples = rec["retained"]
    scheduled = {
        (s, t, h) for t in cases.launches(info) for s, h in cases.pairs(info, t)
    }
    chosen = set(map(tuple, triples))
    if (
        rec["plan"] != launch.PLAN
        or rec["code"] != digest(Path(legacy.__file__))
        or len(chosen) != len(triples)
        or len(chosen) != 3196
        or not chosen <= scheduled
    ):
        raise ValueError("Changed 2026 sensitivity population")
    return triples


def passed(card: dict) -> None:
    review = card["summary"]
    checks = review["checks"]
    if (
        review["failed"]
        or len(checks) != 16
        or not all(v is True for v in checks.values())
        or review["false_allowance_per_1000"] != 3
        or review["decision"] != "independent check only"
    ):
        raise ValueError("Development safeguards failed")


def development(root: Path) -> None:
    if portable_model.NAME != "survival-constant":
        raise ValueError("Only the selected half adjustment is eligible")
    for g, pin in DEVELOPMENT.items():
        local = "pairs-matched" if g == "triplets" else "regional"
        d = root / "unified/models" / local / g / portable_model.NAME
        report = archive.read(
            (d / "timing" if g == "triplets" else d) / "report.json", pin
        )
        passed(report)
        if g == "triplets":
            passed(report["separate"])


def verify_choice(root: Path, choice: str, workers: str | None) -> None:
    """Only the locked development choice may use this one-shot calendar."""
    decision = archive.read(root / "unified/selection-20261228.json", choice)
    if (
        decision["locked"] is not True
        or decision["comparison_only"] is not True
        or decision["qualified_for_release"] is not False
        or decision["name"] != portable_model.NAME
        or decision["reference"] != "r29a"
        or decision["maps"] != dry_diagnosis.PINS["triplets"]
        or decision["daily"] != DEVELOPMENT["triplets"]
        or decision["decision"] != "independent check"
        or decision["concerns"]
        or decision["development"] != DEVELOPMENT
    ):
        raise ValueError("The development decision does not permit a trial")
    if workers is not None:
        check_parallel(root, workers)


def check_parallel(root: Path, pin: str) -> None:
    """Require an exact concurrent reproduction on both development calendars."""
    home = root / "unified"
    trial = archive.read(home / "qc/worker-check.json", pin)
    if (
        trial["inputs"] != check_workers.PINS
        or trial["source"] != digest(Path(check_workers.__file__))
        or [r["group"] for r in trial["records"]] != list(check_workers.PINS)
    ):
        raise ValueError("Missing or different parallel check")
    for record in trial["records"]:
        group = record["group"]
        item = archive.read(
            home / "portable-pairs-v3" / group / "receipt.json",
            check_workers.PINS[group],
        )
        if record["frames"] != 336 or record["sha"] != item["files"][str(record["t"])]:
            raise ValueError("Worker did not reproduce its complete development launch")


def design(input_pin: str, choice: str, workers: str | None) -> dict:
    modules = (
        calendar,
        launch,
        pairs,
        verification,
        portable_score,
        following_verify,
        samples,
        radar.radar,
        radar.radar.storm_archive,
        winds,
    )
    config = {
        "name": portable_model.NAME,
        "plan": launch.PLAN,
        "reference": cases.REF,
        "group": "reserve",
        "inputs": input_pin,
        "choice": choice,
        "parallel_check": workers,
        "runtime": "cpu-1",
        "development": DEVELOPMENT,
        "forecast": portable_model.design(),
        "writer": digest(Path(__file__)),
        "reader": digest(Path(__file__).with_name("blind_score.py")),
        "files": {m.__name__: digest(Path(m.__file__)) for m in modules},
        "rules": score.rules(),
    }
    return json.loads(json.dumps(config, allow_nan=False))


def validate(root: Path, method: str) -> tuple[dict, dict]:
    spec = archive.read(folder(root) / "method.json", method)
    verify_choice(root, spec["choice"], spec["parallel_check"])
    if spec != design(spec["inputs"], spec["choice"], spec["parallel_check"]):
        raise ValueError("Independent recipe changed")
    info = cases.load(root, "reserve", launch.PLAN)
    selected(root, info)
    development(root)
    rec = archive.read(launch.folder(root) / "inventory.json", spec["inputs"])
    if rec != launch.inventory(root, info):
        raise ValueError("Independent launch inputs changed")
    return info, rec["inputs"]


def register(
    root: Path, pin: str, choice: str | None = None, parallel: str | None = None
) -> str:
    path = folder(root)
    with exclusive(path):
        require_blind(root)
        if not choice:
            raise ValueError("Missing development choice")
        verify_choice(root, choice, parallel)
        if any(path.glob("*.npz")) or (path / "receipt.json").exists():
            raise ValueError("Forecasts have already begun")
        info = cases.load(root, "reserve", launch.PLAN)
        selected(root, info)
        development(root)
        source = archive.read(launch.folder(root) / "inventory.json", pin)
        if source != launch.inventory(root, info):
            raise ValueError("Mismatched launch data")
        return freeze(path / "method.json", design(pin, choice, parallel))


def require_all(path: Path, info: dict, method: str) -> dict:
    all_files = {}
    for t in sorted(cases.launches(info)):
        pin = pairs.completed(path, method, info, t)
        if not pin:
            raise ValueError(f"Missing paired forecasts {t}")
        all_files[str(t)] = pin
    if len(all_files) != 30 or {p.stem for p in path.glob("*.npz")} != set(all_files):
        raise ValueError("Unexpected independent paired files")
    return {"plan": launch.PLAN, "method": method, "files": all_files}


def partition(launches: list[int], workers: int) -> tuple[list[int], ...]:
    """Disjoint, deterministic scheduling, independent of weather and predictions."""
    if workers not in (1, 2) or len(set(launches)) != len(launches):
        raise ValueError("Invalid issue scheduling")
    return tuple(launches[j::workers] for j in range(min(workers, len(launches))))


def batch(job: tuple) -> int:
    """One model instance per CPU, never divide the work within a launch."""
    root, method, info, sources, work = job
    path = folder(root)
    require_blind(root)
    if torch.get_num_threads() != 1 or cv2.getNumThreads() != 1:
        raise ValueError("Single-thread forecast required")
    model = portable_model.Model(root)
    for i, t in enumerate(work):
        require_blind(root)
        if shutil.disk_usage(path).free < 25 * 2**30:
            raise RuntimeError("Low disk space")
        begin = time.monotonic()
        x = model.inputs(root, info, t, launch.folder(root), check=i == 0)
        if x.inputs != sources[str(t)]:
            raise ValueError("Different independent predictors")
        control = time.monotonic()
        x.row.m = model.forecast(x)
        require_blind(root)
        pairs.save(path, method, info, x.row, x.dry)
        del x
        LOG.info(
            "Reserve issue %d, control %.1fs, total %.1fs",
            t,
            control - begin,
            time.monotonic() - begin,
        )
    return len(work)


def issue(root: Path, method: str, workers: int = 1) -> str:
    path = folder(root)
    with exclusive(path):
        require_blind(root)
        info, sources = validate(root, method)
        policy = archive.read(path / "method.json", method)
        if workers == 2 and not policy["parallel_check"]:
            raise ValueError("Two-date processing has not been verified")
        pending = [
            t
            for t in cases.launches(info)
            if not pairs.completed(path, method, info, t)
        ]
        jobs = [
            (root, method, info, sources, part) for part in partition(pending, workers)
        ]
        if len(jobs) > 1:
            # Linux CLI only. Each child inherits the process lock. A parent
            # exit cannot let a competing writer begin during a forecast.
            with ProcessPoolExecutor(
                max_workers=2, mp_context=mp.get_context("fork")
            ) as pool:
                completed = sum(pool.map(batch, jobs))
        else:
            completed = sum(map(batch, jobs))
        if completed != len(pending):
            raise ValueError("Missing independent launch")
        require_blind(root)
        validate(root, method)
        return freeze(path / "receipt.json", require_all(path, info, method))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("register", "issue"))
    parser.add_argument("pin")
    parser.add_argument("--choice")
    parser.add_argument("--parallel-check")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    a = parser.parse_args()
    if a.action == "register":
        if a.workers != 1 or not a.choice:
            parser.error(
                "register requires --choice and uses --parallel-check to authorize two workers"
            )
        receipt = register(a.root, a.pin, a.choice, a.parallel_check)
    else:
        if a.choice or a.parallel_check:
            parser.error("Choice and proof must be fixed at registration")
        receipt = issue(a.root, a.pin, a.workers)
    LOG.info("%s %s", a.action, receipt)
