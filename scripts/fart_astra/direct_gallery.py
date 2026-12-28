"""Offline WX Viewer comparison of the two direct issues with measured radar.

Store one PNG as a numerical transport per hour. The three byte channels
are the measured, FART and Astra intensity bins. A zero in all three marks
a location excluded from the common launch and valid-time radar footprint.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.fart_agent import evaluate as metrics
from scripts.fart_agent import files as f
from scripts.fart_astra import audit, direct, prospective

LOG = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("direct_gallery.html")
TOWNS = Path("pipeline/plains/reference-cities.json")
CUTS = tuple(range(5, 75, 5))
THRESHOLDS = (5, 20, 35)


def codes(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if (
        field.ndim != 2
        or field.shape != valid.shape
        or valid.dtype != np.bool_
        or not np.isfinite(field[valid]).all()
    ):
        raise ValueError("Field does not cover measured radar")
    out = np.zeros(valid.shape, "u1")
    out[valid] = np.searchsorted(CUTS, field[valid], side="right") + 1
    for d in THRESHOLDS:
        if not np.array_equal(out >= (1 + d // 5), valid & (field >= d)):
            raise ValueError("Binning changed the 5, 20 or 35 dBZ footprint")
    return out


def png(x: np.ndarray) -> str:
    if (
        x.dtype != np.uint8
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[-1] != 3)
    ):
        raise ValueError("One or three byte channels required")
    io_bytes = io.BytesIO()
    Image.fromarray(x).save(io_bytes, format="PNG", compress_level=5)
    with Image.open(io_bytes) as img:
        if not np.array_equal(x, np.asarray(img)):
            raise ValueError("Palette transport changed values")
    return base64.b64encode(io_bytes.getvalue()).decode("ascii")


def compact(scores: dict) -> dict:
    keys = ("measured", "observed", "forecast", "hits", "fss33", "far", "pod", "csi")
    return {key: scores[key] for key in keys}


def frame(y: np.ndarray, models: dict, first: np.ndarray) -> tuple:
    if tuple(models) != direct.PAIR or y.shape != first.shape:
        raise ValueError("Wrong trial order")
    valid = np.isfinite(y) & np.isfinite(first)
    target = np.where(valid, y, np.nan)
    hold = np.where(np.isfinite(first), first, -32.0)
    fields = (*models.values(), hold)
    index = np.stack(
        [codes(field, valid) for field in (target, *models.values())], axis=-1
    )
    by_d = {}
    for d in THRESHOLDS:
        values = [compact(metrics.scores(metrics.cells(target, z, d))) for z in fields]
        if any(v["measured"] != int(valid.sum()) for v in values):
            raise ValueError("Different supports")
        by_d[str(d)] = values
    return png(index), by_d


def geography(lab: Path, ev: direct.Evidence, home: Path) -> dict:
    folder = lab / "raw" / ev.stamp
    if ev.stamp == audit.ISSUE:
        meta = f.check(folder / "receipt.json", audit.OBS)
    else:
        seal = f.check(home / "sealed.json", ev.score["seal"])
        receipt = f.check(home / "manifest.json", seal["manifest"])
        meta = prospective.issue_inputs(lab, receipt["inputs"])
    if meta["packet"] != f.hash_file(folder / "weather.npz"):
        raise ValueError("Wrong geography")
    with np.load(folder / "weather.npz", allow_pickle=False) as z:
        if not np.array_equal(z["active"], ev.mask):
            raise ValueError("Geography does not match forecast")
        points = z["states"]
    cmd = "M"
    lines = []
    for x, y in points:
        if not np.isfinite(x + y):
            cmd = "M"
            continue
        lines.append(f"{cmd}{x + 0.5:.1f},{y + 0.5:.1f}")
        cmd = "L"
    towns = []
    geo = direct.grid
    for name, lat, lon in json.loads(TOWNS.read_bytes()):
        x, y = geo.transform().transform(lon, lat)
        col = (x - geo.LEFT) / geo.SPACING
        row = (geo.TOP - y) / geo.SPACING
        if (
            0 <= col < geo.WIDTH
            and 0 <= row < geo.HEIGHT
            and ev.mask[int(row), int(col)]
        ):
            towns.append([name, round(col, 1), round(row, 1)])
    if len(towns) < 20 or not lines:
        raise ValueError("Missing geographic layer")
    return {"towns": towns, "path": "".join(lines), "shape": list(ev.mask.shape)}


def generate(lab: Path, report: Path, proof: str, out: Path) -> str:
    diagnostic = report.with_name("persistence-" + report.name)
    prior = f.check(diagnostic, proof)
    ev = direct.Evidence(lab, report, prior["scores"])
    if (
        prior["code"] != f.hash_file(Path(direct.__file__))
        or ev.stamp != prior["issue"]
    ):
        raise ValueError("Unrecognized secondary analysis")
    hours = min(60, ev.score["hours"])
    hold = png(codes(ev.obs0, np.isfinite(ev.obs0)))
    frames = []
    for h in range(1, hours + 1):
        pixels, stats = frame(*ev.fields(h), ev.obs0)
        expected = prior["hourly"][str(h)]["overlap"]
        if stats["20"] != [compact(expected[k]) for k in direct.NAMES]:
            raise ValueError("Prior comparison cannot be reproduced")
        frames.append(
            {"png": pixels, "scores": stats, "time": ev.score["sources"][h - 1]["time"]}
        )
        LOG.info("Rebuilt F%02d", h)
    features = geography(lab, ev, report.parent)
    data = {
        "geometry": features,
        "launch": hold,
        "hours": hours,
        "stamp": ev.stamp,
        "initial": ev.at.isoformat(),
        "prospective": ev.stamp == prospective.ISSUE,
        "frames": frames,
        "thresholds": THRESHOLDS,
        "cuts": CUTS,
    }
    template = TEMPLATE.read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("Missing template slot")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    body = template.replace("__DATA__", payload)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "review.html"
    if not path.exists():
        with path.open("x", encoding="utf-8") as dst:
            dst.write(body)
    if path.read_text() != body:
        raise ValueError("Existing gallery differs")
    return f.record(
        out / "review.json",
        {
            "report": prior["scores"],
            "secondary": proof,
            "issue": ev.stamp,
            "source": f.hash_file(Path(__file__)),
            "cities": f.hash_file(TOWNS),
            "template": f.hash_file(TEMPLATE),
            "output": f.hash_file(path),
            "hours": hours,
            "cells": int(ev.mask.sum()),
            "cuts": CUTS,
            "thresholds": THRESHOLDS,
            "support": "measured at both nominal issue and valid hour",
            "scores": [item["scores"] for item in frames],
            "order": list(direct.NAMES),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("proof")
    p.add_argument("out", type=Path)
    LOG.info("Review %s", generate(**vars(p.parse_args())))
