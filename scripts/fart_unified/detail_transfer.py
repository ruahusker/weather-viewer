"""Frozen 3 km vs 12 km history on development dates with a subpixel control.

Run two forward passes to avoid writing 7 GiB on a portable machine. Freeze
hashes for every forecast before opening the scoring file. Require exact
reproduction on the second pass. No parameter updates or map publication.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as ld
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import detail_bundle as bundle
from scripts.fart_unified import detail_fit as fit
from scripts.fart_unified import detail_model as net
from scripts.fart_unified import detail_score as score

LOG = logging.getLogger(__name__)
MODEL = "a12f3e605d2ad46d00dba2db1c8ab51ecbdafe9e926480b6e672f51e5c372ced"
VALID = "9f3a7a88a7793be78e1759903d833d533e7f63009d367b9e7f4b24c00d033053"
BATCH = 24
CONTRASTS = ("coarse", "detail", "reverse", "rotated")
EXTRA = (
    "forecast_clear1",
    "forecast_clear2",
    "both_clear",
    "movable",
    "movable_clear",
    "forecast_wet",
)
SUBSETS = (*score.SUBSETS, *EXTRA)


def rotate(x: np.ndarray) -> np.ndarray:
    """Reverse offsets inside each complete 12 km square, preserving counts and time."""
    if x.ndim != 4 or x.shape[1:] != (2, 128, 128) or x.dtype != np.uint8:
        raise ValueError("Expected two earlier forecasts")
    parts = x.reshape(len(x), 2, 32, 4, 32, 4)
    known = (parts != 255).all(axis=(1, 3, 5), keepdims=True)
    return np.where(known, parts[:, :, :, ::-1, :, ::-1], parts).reshape(x.shape)


@torch.inference_mode()
def predict(models: dict, data: dict, i: int, device: str = fit.DEVICE) -> np.ndarray:
    if set(data) != set(bundle.PREDICT):
        raise ValueError("Only the clock and preceding forecasts")
    use = slice(i, i + BATCH)
    prior = data["prior"][use]
    when = net.clock(data["issue"][use], data["lead"][use])
    clock = torch.from_numpy(when).to(device)
    x = torch.from_numpy(prior).to(device, dtype=torch.float32)
    out = score.predict(models, x, clock)
    warped = torch.from_numpy(rotate(prior)).to(device, dtype=torch.float32)
    controls = [torch.cat(net.marginals(m(warped, clock)), 1) for m in models["detail"]]
    v = torch.stack(controls).mean(0).cpu().numpy()
    return np.concatenate([out, v[:, None]], axis=1)


def components(
    x: np.ndarray, y: np.ndarray, eligible: np.ndarray, probs: np.ndarray
) -> tuple:
    if (
        eligible.shape != (128, 128)
        or eligible.dtype != bool
        or probs.shape != (4, 5, 128, 128)
    ):
        raise ValueError("Unpaired predictions")
    first, space = score.terms(x, y, probs[:3])
    second, rot = score.terms(x, y, probs[[0, 1, 3]])
    # All four models use the same targets and masks, including at the coast.
    present = np.concatenate([first, second[:, 2:]], axis=1)
    scales = np.concatenate([space, rot[:, 2:]], axis=1)
    known = y[2] > 0
    wet = y[2] == 2
    dry = x < 80
    both = dry.all(0)
    want = (dry[1], dry[0], both, eligible, eligible & both, ~both)
    extra = np.stack([score.components(probs[:, 0], wet, known & m) for m in want])
    return np.concatenate([present, extra], axis=0), scales


def differences(a: np.ndarray) -> dict:
    if a.ndim != 2 or a.shape[1] != len(CONTRASTS):
        raise ValueError("Incorrect controls")
    return {k: ld.paired(a[:, [j, 1]]) for j, k in enumerate(CONTRASTS) if j != 1}


def describe(values: np.ndarray, spatial: np.ndarray, ticks: np.ndarray) -> dict:
    n = len(ticks)
    if (
        not n
        or values.shape != (n, len(SUBSETS), 4, 6)
        or spatial.shape != (n, 2, 4, 2)
    ):
        raise ValueError("Unpaired rows")
    if (values[:, :, :, :2] != values[:, :, :1, :2]).any() or (
        values[:, :, :, 5] != values[:, :, :1, 5]
    ).any():
        raise ValueError("Different scoring denominators")
    idx, b = surface_scores.records(ticks, draws=8000)
    summary = {"scenes": n, "weeks": b.shape[1]}
    for j, name in enumerate(SUBSETS):
        count, yes, p, e, hit, total = np.moveaxis(
            ld.combine(values[:, j], idx, b), -1, 0
        )
        summary[name] = {
            "cells": int(count[0, 0]),
            "wet": int(yes[0, 0]),
            "informative": int(np.count_nonzero(values[:, j, 0, 5])),
            "brier": differences(metrics.ratio(e, count)),
            "auc": differences(metrics.ratio(hit, total)),
            "mean": differences(metrics.ratio(p, count)),
        }
    for j, w in enumerate(score.WIDTHS):
        cross, energy = np.moveaxis(ld.combine(spatial[:, j], idx, b), -1, 0)
        summary["soft" + str(3 * w)] = differences(metrics.ratio(cross, energy))
    return summary


def run(root: Path, g: str, pin: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder = bundle.folder(root, g)
    models = score.models(root, MODEL)
    valid = archive.read(fit.folder(root) / "validation.json", VALID)
    if valid["fit"] != MODEL or valid["code"] != digest(Path(score.__file__)):
        raise ValueError("Unregistered selection")
    d = bundle.read(root, g, pin, True)
    n = len(d["issue"])
    hashes = []
    for i in range(0, n, BATCH):
        z = predict(models, d, i)
        hashes.append(hashlib.sha256(z.tobytes()).hexdigest())
    method = {
        "code": digest(Path(__file__)),
        "prior_check": VALID,
        "models": MODEL,
        "pack": pin,
        "rows": n,
        "batch": BATCH,
        "members": list(CONTRASTS),
        "hashes": hashes,
    }
    sig = freeze(folder / "predictions.json", method)
    LOG.info("Frozen %s forecast hash list %s", g, sig)
    truth = bundle.read(root, g, pin, False)
    bundle.validate({**d, **truth}, True)
    pts = []
    space = []
    for i in range(0, n, BATCH):
        z = predict(models, d, i)
        if hashlib.sha256(z.tobytes()).hexdigest() != hashes[i // BATCH]:
            raise ValueError("Irreproducible forecast")
        for j, p in enumerate(z, i):
            a, b = components(d["prior"][j], truth["radar"][j], truth["eligible"][j], p)
            pts.append(a)
            space.append(b)
        if not i % 480:
            LOG.info("Identical predictions %s %s/%s", g, len(pts), n)
    pts = np.stack(pts)
    space = np.stack(space)
    report = {"group": g, "prediction": sig}
    clock = d["issue"] + (d["lead"] if g == "triplets" else 0)
    for name, where in [("all", np.ones(n, bool)), ("separated", truth["far"])]:
        if name == "separated" and g != "triplets":
            continue
        report[name] = {}
        for key, band in [("late", d["lead"] >= 36), ("earlier", d["lead"] < 36)]:
            m = where & band
            report[name][key] = describe(pts[m], space[m], clock[m])
    LOG.info("Development detail %s %s", g, freeze(folder / "report.json", report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=bundle.COUNTS)
    parser.add_argument("pin")
    a = parser.parse_args()
    run(a.root, a.group, a.pin)
