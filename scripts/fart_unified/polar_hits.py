"""Sensitivity of already scored development hits to stricter native radar screens.

Only scores with a positive original match can lose a hit under these screens.
Visit every qualifying scene. Keep every forecast and every measured pixel
in the accounting, including all zero-hit scenes. This is a diagnostic only.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from collections import defaultdict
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
from scripts.fart_storm import archive
from scripts.fart_unified import polar_audit as audit
from scripts.fart_unified import scene_audit as scenes

LOG = logging.getLogger(__name__)
NAMES = (
    "r29a",
    "candidate",
    "shared",
    "new",
    "withdrawn",
    "new_dry",
    "candidate_alone",
)
TESTS = ("original", "rho90", "rho95", "rho95_reported", "two_levels")
PINS = {
    "fit": audit.SCENES,
    "extra": "3ace8b0619d66d4d878d516095eb95bd76e4d8b8994937f92a17dc514dc8c7f5",
}


def groups(b: np.ndarray, m: np.ndarray, unsupported: np.ndarray) -> np.ndarray:
    if (
        b.shape != m.shape
        or b.shape != unsupported.shape
        or b.ndim != 1
        or unsupported.dtype != bool
        or not np.isfinite([b, m]).all()
    ):
        raise ValueError("Unaligned forecasts")
    a = b >= 20
    c = m >= 20
    new = ~a & c
    return np.stack((a, c, a & c, new, a & ~c, new & unsupported, c & ~a.any()))


def sample(s: str, t: int, y: np.ndarray, at: tuple, reference: np.ndarray) -> dict:
    clock = storm_holdout.stamp(t)
    if clock.year not in (2024, 2025):
        raise ValueError("Development only")
    for i in range(3):
        session = audit.Replay(winds.SESSION)
        try:
            scan = storm_archive.column(session, "K" + s, clock, True)
            break
        except (requests.RequestException, OSError):
            if i == 2:
                raise
            time.sleep(1 + i)
    if scan is None or session.last is None:
        raise ValueError("Missing matching observation")
    idx = audit.select(y, at, scan)
    data = session.last.content
    if hashlib.sha256(data).hexdigest() != scan.meta["sha256"]:
        raise ValueError("Changed scan")
    alternatives = []
    storm_archive.read(
        BytesIO(data),
        clock + timedelta(minutes=10),
        velocity_data=False,
        reflectivity=lambda radar, _: alternatives.extend(audit.copies(radar, scan)),
    )
    truth = y[np.isfinite(y)] >= 20
    fields = [truth]
    for v in alternatives:
        result = storm_archive.echoes(v)[idx, 0]
        if not np.isfinite(result).all():
            raise ValueError("Changed coverage")
        fields.append(result >= 20)
    fields.append(truth & ((scan.dbz[:, idx] >= 20).sum(0) >= 2))
    return {"scan": scan.meta, "hits": matched(np.stack(fields), reference).tolist()}


def matched(fields: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if (
        fields.shape != (len(TESTS), reference.shape[-1])
        or fields.dtype != bool
        or reference.ndim != 2
        or reference.dtype != bool
        or np.any(fields & ~fields[0])
        or np.any(fields[1:3] & ~fields[:2])
        or np.any(fields[3] & ~fields[2])
    ):
        raise ValueError("Radar screens must be nested subsets")
    return (fields[:, None, :] & reference[None, :, :]).sum(2)


def totals(by: dict) -> dict:
    calls = sum(np.asarray(v["calls"]) for v in by.values())
    values = sum(np.asarray(v["hits"]) for v in by.values())
    if not np.array_equal(
        values[:, 0] - values[:, 1], values[:, 4] - values[:, 3]
    ) or np.any(values > calls):
        raise ValueError("Broken hit identities")

    def one(row: np.ndarray) -> dict:
        return {
            k: {
                "hits": int(h),
                "calls": int(n),
                "precision": float(h / n) if n else None,
            }
            for k, h, n in zip(NAMES, row, calls, strict=True)
        }

    return {k: one(z) for k, z in zip(TESTS, values, strict=True)}


def run(root: Path, g: str) -> str:
    if g not in PINS:
        raise ValueError("Development only")
    cv2.setNumThreads(1)
    doc = archive.read(root / f"unified/scenes/{g}.json", PINS[g])
    data = {
        (r["site"], r["issue"] + r["lead"]): r
        for r in doc["rows"]
        if 36 <= r["lead"] <= 60
    }
    reader = scenes.Calendar(root, g)
    folder = root / "unified/qc" / ("hits-" + g)
    folder.mkdir(parents=True, exist_ok=True)
    method = freeze(
        folder / "method.json",
        {
            "group": g,
            "source": PINS[g],
            "score": scenes.SCORES[g],
            "names": list(NAMES),
            "tests": list(TESTS),
            "threshold": 20,
            "code": [
                digest(Path(k))
                for k in (
                    __file__,
                    audit.__file__,
                    scenes.__file__,
                    storm_archive.__file__,
                    audit.volume.__file__,
                )
            ],
        },
    )
    winds.initialize()
    items = {}
    per = defaultdict(dict)
    for t in reader.reader.issues:
        row, dry, y, ids, stats = reader.data(t)
        for i, counts in zip(ids, stats, strict=True):
            if row.h[i] < 36:
                continue
            site = str(row.s[i])
            tick = t + int(row.h[i])
            key = f"{site}-{tick}"
            r = data.pop((site, tick))
            if r["issue"] != t or r["lead"] != row.h[i]:
                raise ValueError("Different scene")
            ok = np.isfinite(y[i])
            forecasts = groups(row.b[i][ok], row.m[i][ok], dry[i][ok])
            calls = forecasts.sum(1)
            truth = y[i][ok] >= 20
            current = forecasts[:, truth].sum(1)
            if not (
                np.array_equal(current[:2], counts[:, 3])
                and np.array_equal(calls[:2], counts[:, 2])
                and np.array_equal(calls[:2], r["measured"][-1])
                and truth.sum() == r["observed"]
            ):
                raise ValueError("Different initial verification")
            if not current.any():
                hits = np.zeros((len(TESTS), len(NAMES)), int).tolist()
            else:
                path = folder / (key + ".json")
                if not path.exists():
                    info = sample(
                        site,
                        tick,
                        y[i],
                        reader.reader.ref.info["centers"][site],
                        forecasts,
                    )
                    freeze(
                        path,
                        {"method": method, "scene": r, "calls": calls.tolist(), **info},
                    )
                info = archive.read(path)
                hits = info["hits"]
                if (
                    info["method"] != method
                    or info["scene"] != r
                    or info["calls"] != calls.tolist()
                    or not np.array_equal(current, hits[0])
                ):
                    raise ValueError("Unmatched verification")
                items[key] = digest(path)
            per[str(t)][key] = {"calls": calls.tolist(), "hits": hits}
        LOG.info(
            "Through %s screened %d volumes, %d scenes remaining",
            t,
            len(items),
            len(data),
        )
    if data:
        raise ValueError("Missing scenes")
    rollup = {t: totals(entries) for t, entries in per.items()}
    all_rows = {k: v for grp in per.values() for k, v in grp.items()}
    return freeze(
        folder / "report.json",
        {
            "method": method,
            "files": items,
            "scenes": len(all_rows),
            "issues": rollup,
            "overall": totals(all_rows),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=PINS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("Hit report %s", run(args.root, args.group))
