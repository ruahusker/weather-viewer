"""Reproduce a native scan when two rays share exactly the same azimuth.

The original verification volumes were projected earlier. Their checksums,
pixel positions and both complete fields are authoritative. Do not change
the original labels. Allow another ordering only if it reproduces every
original value, including the non-scored cells and the 1 km layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pipeline.plains import storm_archive, volume
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout
from scripts.fart_storm import archive, cases
from scripts.fart_unified import blind_quality, blind_score

LOG = logging.getLogger(__name__)
METHOD = "7b30ec3a5b91af79e6f4064b65013395820aa96c571dc920c12f403834e7eedf"
TRUTH = "568f2d80b4e28ecd0688dffd680a724bc6e306c34954fc98ef22fcd16b65a5ab"
FIELDS = "38e8e7b68f2b8a6f383641e159cdda2884967cfad194c0e646f5a4273b6f65b7"
RAYS = volume.rays


def reverse_equal(angles: np.ndarray, bearing: np.ndarray) -> tuple:
    """Only change the choice between rows at exactly equal azimuth."""
    previous, good = RAYS(angles, bearing)
    swap = np.arange(len(angles))
    az, n = np.unique(angles, return_counts=True)
    for angle in az[n > 1]:
        same = np.flatnonzero(angles == angle)
        swap[same] = same[::-1]
    rows = swap[previous]
    if not np.array_equal(angles[rows], angles[previous]):
        raise ValueError("Changed pointing geometry")
    return rows, good


def scalar_equal(angles: np.ndarray, bearing: np.ndarray) -> tuple:
    """Emulate the original scalar sort for a volume with many azimuth ties."""
    rows, good = RAYS(angles, bearing)
    # NumPy may use different orders for equal keys on ARM and x86.
    # Avoid changing precision or the distance comparison in volume.rays.
    host = np.argsort(angles)
    scalar = np.argsort(angles.astype([("azimuth", angles.dtype)]))
    if not np.array_equal(angles[host], angles[scalar]):
        raise ValueError("Not a pure tie reordering")
    remap = np.empty_like(host)
    remap[host] = scalar
    return remap[rows], good


ORDERS = {"normal": RAYS, "reverse_equal": reverse_equal, "scalar_equal": scalar_equal}


def reproduce(
    body: bytes,
    site: str,
    tick: int,
    row: np.ndarray,
    col: np.ndarray,
    expected: np.ndarray,
) -> dict:
    """For each tie order, compare decoded values to the entire archived volume."""
    cutoff = storm_holdout.stamp(tick) + timedelta(minutes=10)
    code = "K" + site
    changes = {}
    for k, order in ORDERS.items():
        stack = volume.Volumes(cutoff)
        with patch.object(volume, "rays", order):
            storm_archive.read(
                BytesIO(body),
                cutoff,
                velocity_data=False,
                reflectivity=lambda radar, meta, stack=stack: stack.collect(
                    code, radar, meta
                ),
            )
        scan = stack.sites[code]
        rr, cc, *_ = storm_archive.geometry()
        if not np.array_equal(row, rr[scan.ids]) or not np.array_equal(
            col, cc[scan.ids]
        ):
            raise ValueError("Different sample geometry")
        seen = storm_archive.echoes(scan)
        if seen.shape != expected.shape or seen.dtype != expected.dtype:
            raise ValueError("Different field type")
        same = (seen == expected) | (np.isnan(seen) & np.isnan(expected))
        changes[k] = {
            "differences": np.count_nonzero(~same, axis=0).tolist(),
            "at20": int(np.count_nonzero((seen[:, 0] >= 20) != (expected[:, 0] >= 20))),
        }
        if same.all():
            return {"points": len(row), "order": k, "checks": changes}
    raise ValueError("No tie order exactly reproduced the original")


def locate(root: Path, site: str, tick: int) -> tuple:
    plan = cases.load(root, "reserve", blind_score.launch.PLAN)
    src = blind_score.reserve(root)
    receipts = archive.read(src / "labels/receipt.json", FIELDS)
    found = []
    for t in cases.launches(plan):
        sites, leads, centers = archive.order(plan, t)
        for i, (s, h) in enumerate(zip(sites, leads, strict=True)):
            j = tick - t - int(h)
            if str(s) != site or int(h) < 36 or j not in (0, 1, 2):
                continue
            values = blind_score.observations(src / "labels", receipts, plan, t)
            found.append((tuple(centers[i]), values[i * 3 + j]))
    if len(found) != 1:
        raise ValueError("Unpaired scan")
    return found[0]


def recover(root: Path, key: str) -> str:
    base = root / "unified/independent-pairs/sensitivity90"
    method = archive.read(base / "method.json", METHOD)
    if method["lock"]["radar"] != TRUTH or method["code"] != digest(
        Path(blind_quality.__file__)
    ):
        raise ValueError("Different radar evaluation")
    src = blind_score.reserve(root) / "truth"
    sig = archive.read(src / "receipt.json", TRUTH)["files"][key]
    site, clock = key.split("-")
    tick = int(clock)
    center, field = locate(root, site, tick)
    loc = storm_holdout.target(src, site, tick)
    if digest(loc) != sig:
        raise ValueError("Changed measurements")
    with np.load(loc, allow_pickle=False) as z:
        item = json.loads(str(z["meta"]))["outcome"]
        row, col, expected = z["row"], z["col"], z["target"]
    winds.initialize()
    with winds.SESSION.get(
        storm_archive.BUCKET + "/" + item["key"], timeout=(8, 55)
    ) as response:
        response.raise_for_status()
        body = response.content
    if hashlib.sha256(body).hexdigest() != item["sha256"]:
        raise ValueError("Changed source bytes")
    detail = reproduce(body, site, tick, row, col, expected)
    order = ORDERS[detail["order"]]
    work = base / "observations"
    if (work / f"{key}.npz").exists():
        raise ValueError("Already measured")
    with patch.object(volume, "rays", order):
        name, result, _ = blind_quality.measure(
            (src, work, METHOD, site, tick, center, field)
        )
    if name != key:
        raise ValueError("Wrong output")
    folder = base / "ties"
    folder.mkdir(exist_ok=True)
    return freeze(
        folder / f"{key}.json",
        {
            "method": METHOD,
            "resolution": detail,
            "code": digest(Path(__file__)),
            "raw": item["sha256"],
            "target": sig,
            "output": result,
            "scan": key,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("key")
    LOG.info("Matched scan %s", recover(**vars(parser.parse_args())))
