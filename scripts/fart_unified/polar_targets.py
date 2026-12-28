"""Rebuild the registered 2020–24 development targets with a .90 native screen.

Each distinct verifying volume is decoded once. All earlier launches aimed at
that site and hour keep the same measured cells and use the same target.
Store four 12 km class counts only. Never expose these as forecast channels.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import requests

from pipeline.plains import storm_archive
from pipeline.plains.observations import instant
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center
from scripts.fart_unified import arrays
from scripts.fart_unified import polar_audit as audit

LOG = logging.getLogger(__name__)
# Within-year rows, unique observations, observations with any 5 dBZ echo.
COUNTS = {
    2020: (4185, 1504, 1479),
    2021: (5668, 2058, 2016),
    2022: (5681, 2065, 1989),
    2023: (5679, 2070, 2000),
    2024: (5764, 2098, 2033),
}


def home(root: Path, year: int) -> Path:
    if year not in COUNTS:
        raise ValueError("Fitting or stopping years only")
    return root / "unified/polar-training" / str(year)


def plan(year: int) -> dict:
    if audit.SCREENS[0] != (0.90, False) or year not in COUNTS:
        raise ValueError("Unexpected target policy")
    return {
        "year": year,
        "expected": list(COUNTS[year]),
        "targets": arrays.OUTCOMES["train"],
        "source": digest(Path(__file__)),
        "screen": list(audit.SCREENS[0]),
        "code": {
            m.__name__: digest(Path(m.__file__))
            for m in (arrays, audit, audit.volume, storm_archive, winds)
        },
    }


def key(s: str, t: int) -> str:
    if s not in ANTENNAS or instant(t).year not in COUNTS:
        raise ValueError("Unregistered target")
    return f"{s}-{t}"


def examples(root: Path, year: int) -> dict:
    if year not in COUNTS:
        raise ValueError("Outside training archive")
    rec = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    count = 0
    by = {}
    for name in sorted(rec["files"]):
        t = int(name)
        if instant(t).year != year:
            continue
        (ss, h), v = arrays.read_file(root / "unified/train/outcomes", rec, t, "y")
        sel = arrays.same_year(t, h)
        for site, lead, y in zip(
            ss[sel].tolist(), h[sel].tolist(), v[sel], strict=True
        ):
            stamp = t + lead
            k = key(site, stamp)
            if (
                not 1 <= lead <= 60
                or y.shape != (128, 128)
                or not np.isfinite(y).any()
                or np.isinf(y).any()
            ):
                raise ValueError("Wrong site or lead")
            count += 1
            if k not in by:
                by[k] = (site, stamp, y.copy())
            elif not np.array_equal(by[k][2], y, equal_nan=True):
                raise ValueError("One storm has inconsistent labels")
    found = (count, len(by), sum(int((x[2] >= 5).any()) for x in by.values()))
    if found != COUNTS[year]:
        raise ValueError(f"Training clocks changed {found}")
    return by


def counts(y: np.ndarray) -> np.ndarray:
    return arrays.fractions(y[None])[0]


def compare(original: np.ndarray, target: np.ndarray) -> None:
    if (
        original.dtype != np.uint8
        or original.shape != (32, 32, 4)
        or original.shape != target.shape
        or target.dtype != np.uint8
        or np.any(original.sum(-1) > 16)
        or not np.array_equal(original.sum(-1), target.sum(-1))
        or np.any(np.cumsum(target[..., ::-1], -1) > np.cumsum(original[..., ::-1], -1))
    ):
        raise ValueError("Tighter screen added labels or changed exposure")


def decode(s: str, t: int, y: np.ndarray) -> tuple:
    if instant(t).year not in COUNTS:
        raise ValueError("Outside training years")
    if not (y >= 5).any():
        return "clear", counts(y)
    stamp = instant(t)
    for attempt in range(3):
        stream = audit.Replay(winds.SESSION)
        try:
            scan = storm_archive.column(stream, "K" + s, stamp, True)
            if scan is not None and stream.last is not None:
                break
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
        time.sleep(attempt + 1)
    else:
        raise ValueError(f"Missing previously measured training volume {s} {t}")
    idx = audit.select(y, center(s), scan)
    data = stream.last.content
    sha = hashlib.sha256(data).hexdigest()
    if scan.meta["sha256"] != sha:
        raise ValueError("Mismatched archive volume")
    copies = []
    storm_archive.read(
        BytesIO(data),
        stamp + timedelta(minutes=10),
        velocity_data=False,
        reflectivity=lambda raw, _: copies.extend(audit.copies(raw, scan)),
    )
    raw = storm_archive.echoes(copies[0])[idx, 0]
    ok = np.isfinite(y)
    if not np.isfinite(raw).all() or np.any(raw > y[ok]):
        raise ValueError("Unexpected weather return after screening")
    result = y.copy()
    result[ok] = raw
    return sha, counts(result)


def read(file: Path, method: str, k: str, y: np.ndarray) -> np.ndarray:
    if file.is_symlink():
        raise ValueError("Invalid training path")
    with np.load(file, allow_pickle=False) as z:
        sha = str(z["scan"])
        if (
            str(z["key"]) != k
            or str(z["method"]) != method
            or str(z["source"]) != hashlib.sha256(y.tobytes()).hexdigest()
            or (len(sha) != 64 if (y >= 5).any() else sha != "clear")
        ):
            raise ValueError("Different target or input scan")
        result = z["target"]
    compare(counts(y), result)
    return result


def sample(item: tuple) -> tuple:
    s, t, y, dest, pin = item
    k = key(s, t)
    file = dest / (k + ".npz")
    if not file.exists():
        if shutil.disk_usage(dest).free < 24 * 2**30:
            raise RuntimeError("Leave room for other processing")
        scan, target = decode(s, t, y)
        tmp = file.with_suffix(f".{os.getpid()}.part")
        with tmp.open("wb") as buf:
            np.savez_compressed(
                buf,
                method=pin,
                key=k,
                scan=scan,
                source=hashlib.sha256(y.tobytes()).hexdigest(),
                target=target,
            )
        read(tmp, pin, k, y)
        tmp.replace(file)
    target = read(file, pin, k, y)
    return k, digest(file), np.stack([counts(y), target]).sum((1, 2), dtype="i8")


def build(root: Path, year: int, workers: int) -> str:
    dest = home(root, year)
    dest.mkdir(parents=True, exist_ok=True)
    sig = freeze(dest / "method.json", plan(year))
    rows = examples(root, year)
    files = {}
    totals = np.zeros((2, 4), dtype="i8")
    start = time.monotonic()
    jobs = [(*x, dest, sig) for x in rows.values()]
    with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
        for k, pin, sizes in pool.map(sample, jobs):
            files[k] = pin
            totals += sizes
            if len(files) in (1, 10, len(rows)) or len(files) % 100 == 0:
                LOG.info(
                    "%d verified %d/%d in %.1fs",
                    year,
                    len(files),
                    len(rows),
                    time.monotonic() - start,
                )
    if set(files) != set(rows) or totals[0].sum() != totals[1].sum():
        raise ValueError("Incomplete target year")
    LOG.info("Year %d unique radar counts %s", year, totals.tolist())
    return freeze(
        dest / "receipt.json",
        {"files": files, "method": sig, "counts": totals.tolist()},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("years", nargs="+", choices=COUNTS, type=int)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    a = p.parse_args()
    for yr in a.years:
        LOG.info("Targets %d %s", yr, build(a.root, yr, a.workers))
