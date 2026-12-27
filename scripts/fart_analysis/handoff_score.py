"""Compare matched valid hours on Dec 27. No tuning on actual national outcomes."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.grids import Reader
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics, short_leads
from scripts.fart_moisture.score_live import image

LOG = logging.getLogger(__name__)
HOURS = range(4, 8)
DAY = "20261227"


def components(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    good = np.isfinite(y)
    if not np.isfinite(x[good]).all():
        raise ValueError("Missing forecast on measured ground")
    wet = good & (y >= 20)
    forecast = good & (x >= 20)
    n = metrics.box(good, 11)
    support = (n >= 0.9 * 121) & good
    a = metrics.box(wet, 11)[support] / n[support]
    b = metrics.box(forecast, 11)[support] / n[support]
    return np.array(
        [
            good.sum(),
            wet.sum(),
            forecast.sum(),
            (wet & forecast).sum(),
            2 * np.sum(a * b, dtype=float),
            np.sum(a * a + b * b, dtype=float),
        ]
    )


def summary(rows: np.ndarray) -> dict:
    if (
        rows.ndim != 3
        or rows.shape[1:] != (4, 6)
        or not np.array_equal(
            rows[:, :, :2], np.broadcast_to(rows[:, :1, :2], rows[:, :, :2].shape)
        )
    ):
        raise ValueError("Different scans")
    report = {}
    for h, (n, y, x, a, p, q) in zip(HOURS, rows.sum(0), strict=True):
        report[f"F{h:02d}"] = {
            "cells": int(n),
            "echo": int(y),
            "predicted": int(x),
            "hits": int(a),
            "fss33": float(p / q),
            "csi": float(a / (x + y - a)),
            "detection": float(a / y),
            "false_fraction": float(1 - a / x),
        }
    return report


def run(root: Path, data: Path, dest: Path) -> None:
    public = []
    tracked = []
    scanned = {}
    for v in (*range(7, 13), 18, 19, 20):
        valid = DAY + f"{v:02d}"
        target = datetime.strptime(valid, "%Y%m%d%H").replace(tzinfo=UTC)
        scan = root / "truth" / f"radar-{valid}.npz"
        identity = digest(scan)
        y = short_leads.observation(scan)[0]
        issued = []
        prior = []
        receipts = {}
        for h in HOURS:
            marker = DAY + f"{v - h:02d}"
            proof = root / "short" / marker / "receipt.json"
            if v <= 12:
                scores = root / "short-observed" / marker / (valid + ".npz")
                with np.load(scores, allow_pickle=False) as r:
                    m = json.loads(str(r["meta"]))
                    if (
                        m["h"] != h
                        or m["valid"] != valid
                        or m["obs"] != identity
                        or not m["completed_before_valid"]
                        or m["archive"] != digest(proof)
                    ):
                        raise ValueError("Stale archived scores")
                    z = r["actual"][0, 1, :6]
                    if v == 7:
                        check = components(
                            y,
                            image(
                                Reader(root / "short", marker)._row("reflectivity", h)
                            ),
                        )
                        np.testing.assert_allclose(z, check, atol=1e-4, rtol=1e-7)
                receipts[marker] = digest(scores)
            else:
                path = data / "plains/experiments/tracked" / marker / f"f{h:02d}.npz"
                if datetime.fromtimestamp(path.stat().st_mtime, UTC) >= target:
                    raise ValueError("Post-event forecast")
                with np.load(path, allow_pickle=False) as r:
                    if str(r["issue"]) != marker or int(r["lead"]) != h:
                        raise ValueError("Wrong sample")
                    if proof.exists():
                        np.testing.assert_allclose(
                            Reader(root / "short", marker)._row("reflectivity", h),
                            r["composite"],
                            atol=0.0051,
                            rtol=0,
                        )
                    z = components(y, image(r["composite"]))
                    prior.append(components(y, image(r["tracked"])))
                receipts[marker] = digest(path)
            issued.append(z)
        scanned[valid] = {"radar": identity, "forecasts": receipts}
        public.append(issued)
        if prior:
            tracked.append(prior)
        LOG.info("Matched %s", valid)
    x = np.array(public)
    t = np.array(tracked)
    report = {
        "script": digest(Path(__file__)),
        "observed": scanned,
        "morning": summary(x[:6]),
        "all": summary(x),
        "later": summary(x[-3:]),
        "later_tracked": summary(t),
        "published_components": x.tolist(),
        "tracked_components": t.tolist(),
    }
    LOG.info("Matched handoff %s", freeze(dest, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--data", default=Path("data"), type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    run(a.root, a.data, a.dest)
