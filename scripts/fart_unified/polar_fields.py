"""Matched 20 dBZ sensitivity masks for late *development* radar only.

No forecast participates in deciding which volumes to read. Keep availability
unchanged, store only four flags at originally wet cells and never write an
unfiltered Level II volume to disk. Do not replace registered radar targets.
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
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout
from scripts.fart_storm import archive, cases
from scripts.fart_unified import arrays, satellite
from scripts.fart_unified import polar_audit as audit
from scripts.fart_unified import polar_hits as hits

LOG = logging.getLogger(__name__)
GROUPS = {"extra": 2024, "fit": 2025}


def folder(root: Path, g: str) -> Path:
    if g not in GROUPS:
        raise ValueError("Development radar only")
    return root / "unified/qc" / ("fields-" + g)


def method(g: str) -> dict:
    if g not in GROUPS:
        raise ValueError("No independent verification here")
    return {
        "plan": satellite.PLANS[g],
        "outcomes": arrays.OUTCOMES[g],
        "tests": list(hits.TESTS),
        "code": {
            m.__name__: digest(Path(m.__file__))
            for m in (audit, hits, storm_archive, audit.volume, arrays, winds)
        },
        "reader": digest(Path(__file__)),
    }


def pack(fields: np.ndarray) -> np.ndarray:
    if (
        fields.dtype != bool
        or fields.ndim != 2
        or fields.shape[0] != len(hits.TESTS)
        or np.any(fields[1:] & ~fields[0])
        or np.any(fields[2:4] & ~fields[1:3])
    ):
        raise ValueError("Masks can only withdraw originally wet cells")
    return np.packbits(fields[1:, fields[0]], axis=1)


def masks(y: np.ndarray, bits: np.ndarray) -> np.ndarray:
    count = int((y >= 20).sum())
    if (
        y.shape != (128, 128)
        or y.dtype != np.float32
        or np.isinf(y).any()
        or bits.dtype != np.uint8
        or bits.shape != (len(hits.TESTS) - 1, (count + 7) // 8)
    ):
        raise ValueError("Unexpected development masks or tile geometry")
    x = np.broadcast_to(y >= 20, (len(hits.TESTS), *y.shape)).copy()
    x[1:, y >= 20] = np.unpackbits(bits, axis=1, count=count)
    if not np.array_equal(pack(x.reshape(len(x), -1)), bits):
        raise ValueError("Different saved masks")
    return x


def read(file: Path, key: str, method_pin: str, y: np.ndarray) -> np.ndarray:
    if file.is_symlink():
        raise ValueError("Unexpected mask link")
    with np.load(file, allow_pickle=False) as z:
        if (
            str(z["method"]) != method_pin
            or str(z["key"]) != key
            or str(z["source"]) != hashlib.sha256(y.tobytes()).hexdigest()
            or len(str(z["sha"])) != 64
        ):
            raise ValueError("Unmatched original volume")
        return masks(y, z["bits"])


def sample(site: str, tick: int, at: tuple, y: np.ndarray) -> tuple:
    stamp = storm_holdout.stamp(tick)
    if stamp.year not in GROUPS.values() or not (y >= 20).any():
        raise ValueError("Only qualifying development hours")
    for attempt in range(3):
        stream = audit.Replay(winds.SESSION)
        try:
            scan = storm_archive.column(stream, "K" + site, stamp, True)
            if scan is not None and stream.last is not None:
                break
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)
    else:
        raise ValueError("Previously measured volume absent")
    idx = audit.select(y, at, scan)
    data = stream.last.content
    if hashlib.sha256(data).hexdigest() != scan.meta["sha256"]:
        raise ValueError("Volume changed")
    copies = []
    storm_archive.read(
        BytesIO(data),
        stamp + timedelta(minutes=10),
        velocity_data=False,
        reflectivity=lambda raw, _: copies.extend(audit.copies(raw, scan)),
    )
    truth = y[np.isfinite(y)] >= 20
    values = [truth]
    for new in copies:
        dbz = storm_archive.echoes(new)[idx, 0]
        if not np.isfinite(dbz).all():
            raise ValueError("Coverage changed")
        values.append(dbz >= 20)
    values.append(truth & ((scan.dbz[:, idx] >= 20).sum(0) >= 2))
    return scan.meta, pack(np.stack(values))


def process(job: tuple) -> tuple:
    dest, pin, site, tick, at, y = job
    key = f"{site}-{tick}"
    file = dest / (key + ".npz")
    if not file.exists():
        if shutil.disk_usage(dest).free < 24 * 2**30:
            raise RuntimeError("Free space too low")
        meta, bits = sample(site, tick, at, y)
        tmp = file.with_suffix(f".{os.getpid()}.part")
        with tmp.open("wb") as buf:
            np.savez_compressed(
                buf,
                key=key,
                method=pin,
                bits=bits,
                sha=meta["sha256"],
                source=hashlib.sha256(y.tobytes()).hexdigest(),
                archive=meta["key"],
                start=meta["start"],
                end=meta["end"],
            )
        read(tmp, key, pin, y)
        tmp.replace(file)
    read(file, key, pin, y)
    return key, digest(file)


def run(root: Path, g: str, workers: int) -> str:
    dest = folder(root, g)
    dest.mkdir(parents=True, exist_ok=True)
    pin = freeze(dest / "method.json", method(g))
    info = cases.load(root, g, satellite.PLANS[g])
    target = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    issues = sorted(cases.launches(info))
    if set(target["files"]) != set(map(str, issues)):
        raise ValueError("Incomplete calendar")
    visited = set()
    valid = 0
    scanned = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
        for j, t in enumerate(issues, 1):
            site, h, _ = archive.order(info, t)
            leads = h.repeat(3) + np.tile(np.arange(3), len(h))
            (_, _), y = arrays.read_file(
                root / "unified" / g / "outcomes",
                target,
                t,
                "y",
                (site.repeat(3), leads),
            )
            items = []
            for s, lead, field in zip(
                site.repeat(3).tolist(), leads.tolist(), y, strict=True
            ):
                if lead < 36:
                    continue
                tick = t + lead
                if (
                    not 36 <= lead <= 60
                    or (s, tick) in visited
                    or storm_holdout.stamp(tick).year != GROUPS[g]
                ):
                    raise ValueError("Wrong development clock or duplicate")
                visited.add((s, tick))
                valid += int(np.isfinite(field).any())
                if (field >= 20).any():
                    items.append(
                        (
                            dest,
                            pin,
                            s,
                            tick,
                            tuple(info["centers"][s]),
                            field.astype("f"),
                        )
                    )
            for k, p in pool.map(process, items):
                scanned[k] = p
                if len(scanned) in (1, 10) or len(scanned) % 100 == 0:
                    LOG.info(
                        "%s verified %d eligible volumes in %.1fs",
                        g,
                        len(scanned),
                        time.monotonic() - start,
                    )
            LOG.info(
                "%s launch %d/%d verified %d of %d scenes, %d measured",
                g,
                j,
                len(issues),
                len(scanned),
                len(visited),
                valid,
            )
    return freeze(
        dest / "receipt.json",
        {"method": pin, "files": scanned, "measured": valid, "requested": len(visited)},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("g", choices=GROUPS)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = ap.parse_args()
    LOG.info("Quality fields %s", run(args.root, args.g, args.workers))
