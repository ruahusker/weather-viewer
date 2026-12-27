"""Measure the F12–13 echo transition on exact public and private grids.

Report area changes, cell overlap and scale-aware continuity separately.
The smoothest sequence can be a permanently wrong one. Pair onset and
departure with the changing measured radar footprint when available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.grids import Reader
from pipeline.plains.observations import instant
from scripts.fart_moisture.score_live import evolution, image, load_frame, utc_hour
from scripts.fart_moisture.truth import digest

LOG = logging.getLogger(__name__)


def stamp(init: str, h: int) -> str:
    return instant(utc_hour(init) + h).strftime("%Y%m%d%H")


def change(
    before: np.ndarray, after: np.ndarray, threshold: int = 20
) -> dict[str, float]:
    if (
        before.shape != after.shape
        or before.ndim != 2
        or not np.array_equal(np.isfinite(before), np.isfinite(after))
    ):
        raise ValueError("Forecast grid changed between frames")
    present = np.isfinite(before)
    if not present.any():
        raise ValueError("Empty continuity domain")
    a, b = before >= threshold, after >= threshold
    result = {
        "before": int(a.sum()),
        "after": int(b.sum()),
        "retained": int((a & b).sum()),
        "born": int((~a & b).sum()),
        "gone": int((a & ~b).sum()),
    }
    for width in (11, 33):

        def total(x: np.ndarray, width: int = width) -> np.ndarray:
            return cv2.boxFilter(
                x.astype("f"),
                -1,
                (width, width),
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )

        n = total(present)
        use = present & (n >= 0.9 * width**2)
        x = total(a)[use] / n[use]
        y = total(b)[use] / n[use]
        result[f"cross{width * 3}"] = float(2 * np.sum(x * y, dtype=float))
        result[f"scale{width * 3}"] = float(np.sum(x * x + y * y, dtype=float))
    return result


def launch(root: Path, init: str) -> list[dict]:
    rd = Reader(root / "issued", init)
    base = root / "private" / init
    rows = []
    first = load_frame(base / "f13.npz", stamp(init, 13))
    if first.source == "reconstructed":
        raise ValueError("Require a real F12")
    seq = first.methods
    prev = None
    previous = ""
    for h in range(10, 16):
        when = stamp(init, h)
        if h <= 12:
            raw = rd._row("reflectivity", h)
            if not np.isfinite(raw).all():
                raise ValueError("Missing issued echoes")
            fields = [image(raw)] * len(seq)
            fingerprint = hashlib.sha256(raw.tobytes()).hexdigest()
        else:
            path = base / f"f{h:02d}.npz"
            if not path.exists():
                break
            frame = load_frame(path, when)
            if seq != frame.methods or frame.generated >= instant(utc_hour(when)):
                raise ValueError("Forecast methods or clock changed")
            fields = [image(f) for f in frame.fields]
            fingerprint = frame.digest
        if prev is not None:
            a = root / "truth" / f"radar-{stamp(init, h - 1)}.npz"
            b = root / "truth" / f"radar-{when}.npz"
            flow = None
            if a.exists() and b.exists():
                scans = []
                for src in (a, b):
                    with np.load(src) as z:
                        if (
                            src.stem != "radar-" + str(z["stamp"])
                            or len(json.loads(str(z["sites"]))) < 65
                        ):
                            raise ValueError("Bad timestamp or radar coverage")
                        scans.append(image(z["composite"]))
                flow = evolution(scans[0], scans[1], prev, fields)
            for i, name in enumerate(seq):
                if h <= 12 and i > 0:
                    continue
                info = {
                    "issue": init,
                    "source": first.source,
                    "lead": h,
                    "valid": when,
                    "method": name if h > 12 else "issued_short",
                    "before": previous,
                    "after": fingerprint,
                    "change": change(prev[i], fields[i]),
                }
                if flow is not None:
                    info.update(motion=flow[i].tolist(), radar=[digest(a), digest(b)])
                rows.append(info)
        prev, previous = fields, fingerprint
    return rows


def summary(rows: list[dict]) -> dict:
    total = {}
    for row in rows:
        k = f"F{row['lead']}-{row['method']}"
        block = total.setdefault(
            k, {"n": 0, "verified": 0, "motion": np.zeros((2, 5)), "change": {}}
        )
        block["n"] += 1
        if "motion" in row:
            block["motion"] += np.asarray(row["motion"])
            block["verified"] += 1
        for field, n in row["change"].items():
            block["change"][field] = block["change"].get(field, 0) + n
    for rec in total.values():
        z = rec["change"]
        rec["motion"] = rec["motion"].tolist()
        rec["overlap"] = z["retained"] / max(1, z["retained"] + z["born"] + z["gone"])
        rec["growth"] = z["after"] / max(z["before"], 1)
        rec["continuity33"] = z["cross33"] / max(1e-12, z["scale33"])
        rec["continuity99"] = z["cross99"] / max(1e-12, z["scale99"])
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("issues", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    dest = args.root / "handover"
    dest.mkdir(exist_ok=True)
    for run in args.issues:
        report = launch(args.root, run)
        tmp = dest / f"{run}.part"
        tmp.write_text(json.dumps(report, allow_nan=False))
        tmp.replace(tmp.with_suffix(".json"))
        LOG.info("%s %s transitions and controls", run, len(report))
    records = [
        row for f in sorted(dest.glob("20*.json")) for row in json.loads(f.read_text())
    ]
    totals = summary(records)
    (dest / "report.json").write_text(json.dumps(totals, indent=2, allow_nan=False))
