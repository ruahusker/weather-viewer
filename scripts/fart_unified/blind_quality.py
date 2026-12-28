"""Secondary native-radar sensitivity only after the official paired score.

A complete independent report, locked forecasts, observation receipt and
matched scan checksums are required. Reopen only exact original raw volumes
which can lose an event at 20 dBZ. The two calendars, measured support and
all forecast fields are fixed. This program cannot issue or select forecasts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import numpy as np

from pipeline.plains import storm_archive, volume
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout
from scripts.fart_storm import archive, cases, evaluation, score
from scripts.fart_unified import (
    blind_run,
    blind_score,
    polar_audit,
    polar_rescore,
    portable_pairs,
    verification,
)

LOG = logging.getLogger(__name__)
# The final holdout adds a positive lower confidence bound to the 16
# development checks. A properly completed test may have a failing result.
INDEPENDENT_CHECKS = frozenset(
    {
        "primary",
        "equal_area",
        "detection",
        "critical_success",
        "false_alarm_ratio",
        "false_coverage",
        "stale",
        "retained",
        "weak_fss",
        "strong",
        "earlier_fss",
        "earlier_csi",
        "paired_gain",
        "two_hour_stale",
        "two_hour_retained",
        "separates_continuing_and_clearing",
        "development_or_exit",
    }
)


def complete(group: dict) -> bool:
    summary = group.get("summary", {})
    checks = summary.get("checks", {})
    failed = summary.get("failed")
    return (
        set(checks) == INDEPENDENT_CHECKS
        and all(type(v) is bool for v in checks.values())
        and isinstance(failed, list)
        and sorted(failed) == sorted(k for k, v in checks.items() if not v)
        and summary.get("false_allowance_per_1000") == 3.0
    )


def check(root: Path, pin: str) -> tuple:
    directory = blind_run.folder(root)
    # Fail closed before reading even an observation inventory.
    published = archive.read(directory / "report.json", pin)
    if (
        published.get("independent") is not True
        or len(published["files"]) != 30
        or not all(
            complete(published.get(group, {})) for group in ("main", "sensitivity")
        )
    ):
        raise ValueError("Completed independent results required")
    method = archive.read(
        directory / "verification/method.json", published["signature"]
    )
    if method["reader"] != digest(Path(blind_score.__file__)):
        raise ValueError("Independent scoring code changed")
    info, rec, lock = blind_score.locked(root, method["forecast"])
    obs = blind_score.outcome(root, method["forecast"], method["fields"], rec, lock)
    if set(rec["files"]) != set(published["files"]):
        raise ValueError("Missing official results")
    original = verification.join(directory / "verification", published["files"])
    reproduced = blind_score.compare_all(original, blind_run.selected(root, info))
    if any(published[k] != v for k, v in json.loads(json.dumps(reproduced)).items()):
        raise ValueError("Official result not reproduced")
    return published, info, rec, obs, lock


def native(
    site: str, tick: int, key: str, sha: str, center: tuple, y: np.ndarray
) -> np.ndarray:
    """Read one recorded Level II volume and repeat its original geometry and time checks."""
    clock = storm_holdout.stamp(tick)
    code = "K" + site
    prefixes = [
        f"{h:%Y/%m/%d}/{code}/{code}{h:%Y%m%d_%H}"
        for h in (clock, clock - timedelta(hours=1))
    ]
    if (
        not re.fullmatch(r"[A-Z0-9]{3}", site)
        or not re.fullmatch("[a-f0-9]{64}", sha)
        or not any(re.fullmatch(prefix + r"\d{4}_V06", key) for prefix in prefixes)
    ):
        raise ValueError("Unrecognized archive item")
    with winds.SESSION.get(
        storm_archive.BUCKET + "/" + key, stream=True, timeout=(8, 55)
    ) as response:
        response.raise_for_status()
        n = int(response.headers.get("Content-Length", "0"))
        if not 0 < n <= 35_000_000:
            raise ValueError("Unexpected volume size")
        body = response.content
    if len(body) != n or hashlib.sha256(body).hexdigest() != sha:
        raise ValueError("No substitute radar volume is allowed")
    cutoff = clock + timedelta(minutes=10)
    source = volume.Volumes(cutoff)
    changed = []

    def collect(radar, details: dict) -> None:
        source.collect(code, radar, details)
        if code not in source.sites:
            raise ValueError("Original radar missing")
        changed.extend(polar_audit.copies(radar, source.sites[code]))

    storm_archive.read(BytesIO(body), cutoff, velocity_data=False, reflectivity=collect)
    if len(changed) != len(polar_audit.SCREENS) or polar_audit.SCREENS[0] != (
        0.90,
        False,
    ):
        raise ValueError("Unexpected correlation screen")
    idx = polar_audit.select(y, center, source.sites[code])
    replacement = storm_archive.echoes(changed[0])[idx, 0]
    if not np.isfinite(replacement).all() or np.any(replacement > y[np.isfinite(y)]):
        raise ValueError("Screen added a return or removed coverage")
    out = np.zeros(y.shape, bool)
    out[np.isfinite(y)] = replacement >= 20
    return out


def labels(y: np.ndarray, screen: np.ndarray) -> np.ndarray:
    if (
        y.shape != (128, 128)
        or np.isinf(y).any()
        or screen.dtype != bool
        or screen.shape != y.shape
        or np.any(screen & ~(y >= 20))
    ):
        raise ValueError("Require a subset of originally positive cells")
    return np.where(np.isfinite(y), 20.0 * screen, np.nan).astype("f")


def measure(job: tuple) -> tuple:
    parent, work, method, site, tick, center, y = job
    if storm_holdout.stamp(tick).year != 2026 or not (y >= 20).any():
        raise ValueError("Unqualified secondary volume")
    key = f"{site}-{tick}"
    target = storm_holdout.target(parent, site, tick)
    with np.load(target, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["valid"] != tick or meta["site"] != site:
            raise ValueError("Mismatched source")
    item = meta["outcome"]
    file = work / (key + ".npz")
    identity = hashlib.sha256(y.tobytes()).hexdigest()
    if file.is_symlink():
        raise ValueError("Unexpected link")
    if not file.exists():
        if shutil.disk_usage(work).free < 24 * 2**30:
            raise RuntimeError("Insufficient space")
        new = native(site, tick, item["key"], item["sha256"], center, y)
        bits = np.packbits(new[y >= 20])
        with file.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f,
                key=key,
                method=method,
                scan=item["sha256"],
                original=identity,
                bits=bits,
            )
        file.with_suffix(".part").replace(file)
    with np.load(file, allow_pickle=False) as z:
        bits = z["bits"]
        if (
            str(z["method"]) != method
            or str(z["key"]) != key
            or str(z["scan"]) != item["sha256"]
            or str(z["original"]) != identity
            or bits.dtype != np.uint8
            or bits.shape != ((int((y >= 20).sum()) + 7) // 8,)
        ):
            raise ValueError("Changed secondary observation")
    wet = y >= 20
    mask = np.zeros_like(wet)
    mask[wet] = np.unpackbits(bits, count=int(wet.sum()))
    if not np.array_equal(np.packbits(mask[wet]), bits):
        raise ValueError("Invalid padding")
    return key, digest(file), mask


def group(data: dict) -> dict:
    ok = data["base"] >= 36
    stats = evaluation.scoring.group(data, ok, data["pair_base"] >= 36, 8000)
    stats["weather_support"] = evaluation.summarize_strata(data, ok)
    return polar_rescore.extract(stats)


def run(root: Path, pin: str, workers: int) -> str:
    published, info, rec, obs, lock = check(root, pin)
    directory = blind_run.folder(root)
    source = blind_score.reserve(root)
    dest = directory / "sensitivity90"
    work = dest / "observations"
    work.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "report": pin,
            "lock": lock,
            "code": digest(Path(__file__)),
            "modules": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    polar_audit,
                    polar_rescore,
                    storm_archive,
                    volume,
                    verification,
                )
            },
            "screen": [0.90, False],
            "only": 20,
            "late": [36, 60],
        },
    )
    frames = []
    moves = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
        for ix, t in enumerate(cases.launches(info), 1):
            sites, leads, centers = archive.order(info, t)
            y = blind_score.observations(source / "labels", obs, info, t)
            jobs = []
            for i, (s, h, c) in enumerate(zip(sites, leads, centers, strict=True)):
                if h < 36:
                    if h + 2 >= 36:
                        raise ValueError("Unexpected split window")
                    continue
                for k in range(3):
                    field = y[3 * i + k]
                    if (field >= 20).any():
                        jobs.append(
                            (
                                source / "truth",
                                work,
                                method,
                                str(s),
                                t + int(h) + k,
                                tuple(c),
                                field,
                            )
                        )
            answered = {}
            for key, checksum, mask in pool.map(measure, jobs):
                if key in files:
                    raise ValueError("Repeated observation")
                files[key] = checksum
                answered[key] = mask
            row, dry = portable_pairs.read_pair(
                directory / f"{t}.npz", rec["files"][str(t)], info, t, rec["method"]
            )
            for i, (s, h, c) in enumerate(zip(sites, leads, centers, strict=True)):
                if h < 36:
                    continue
                sl = slice(3 * i, 3 * i + 3)
                measured = []
                for j, field in enumerate(y[sl]):
                    wet = field >= 20
                    mask = answered[f"{s}-{t + int(h) + j}"] if wet.any() else wet
                    measured.append(labels(field, mask))
                a, b = evaluation.compare(
                    np.stack(measured),
                    np.stack([row.b[sl], row.m[sl]], axis=1),
                    int(h),
                    t,
                    str(s),
                    c,
                    row.mask[sl.start],
                    dry[sl],
                )
                frames.extend(a)
                moves.extend(b)
            LOG.info(
                "Checked %d/%d complete launches and %d native volumes",
                ix,
                len(rec["files"]),
                len(files),
            )
    counts = evaluation.aggregate(frames, moves)
    subset = score.restricted(counts, blind_run.selected(root, info))
    results = {}
    for key, view in (("main", counts), ("sensitivity", subset)):
        original = polar_rescore.extract(published[key]["late"])
        paired = {"original": original, "rho90": group(view)}
        polar_rescore.verify(published[key], paired, None)
        if any(
            original[k] != paired["rho90"][k]
            for k in ("frames", "windows", "weeks", "sites")
        ):
            raise ValueError("Verification sample changed")
        results[key] = paired
    return freeze(
        dest / "report.json", {"method": method, "files": files, "late20": results}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    options = parser.parse_args()
    with blind_run.exclusive(blind_run.folder(options.root)):
        LOG.info("Secondary late report %s", run(**vars(options)))
