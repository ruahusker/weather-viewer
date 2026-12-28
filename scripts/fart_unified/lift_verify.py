"""Freeze, then compare physics-only initiation scores on the 24 launches.

Each contribution uses the actual count of measured 3 km pixels. The two
ranking diagnostics compare wet and clear pixels within the same 12 km
probability grids. Restrict pairs to the same issue and valid hour, or
additionally the same radar site. Use launch weeks for paired intervals.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as ld
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import lift_data as data
from scripts.fart_unified import lift_fit as fit
from scripts.fart_unified import lift_net as net
from scripts.fart_unified import patch_discrimination as disc

LOG = logging.getLogger(__name__)
GROUP = "fit"
COMPARE = (
    ("clock", "point"),
    ("point", "tail"),
    ("tail", "lift"),
    ("rotated", "lift"),
    ("local", "lift"),
    ("likelihood", "lift"),
    ("clock", "lift"),
)
CUTS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
SCORES = ("brier", "site", "hour", "probability")


def ensemble(root: Path, pin: str, device: str = fit.DEVICE) -> dict:
    home = fit.home(root)
    r = archive.read(home / "receipt.json", pin)
    sig = r["method"]
    if archive.read(home / "method.json", sig) != fit.policy() or len(
        r["models"]
    ) != len(net.ARMS) * len(net.SEEDS):
        raise ValueError("Different fits")
    models = {}
    for arm in net.ARMS:
        group = []
        for j in range(len(net.SEEDS)):
            key = fit.key(arm, j)
            v = fit.verify(home, sig, key, r["models"][key])
            t = np.repeat(np.array(sorted(v["train"] + v["hold"])), data.N)
            a, b = net.split(t, j)
            if not np.array_equal(np.unique(t[a]), v["train"]) or not np.array_equal(
                np.unique(t[b]), v["hold"]
            ):
                raise ValueError("Different calibration months")
            model = net.Detector(arm)
            model.load_state_dict(
                torch.load(
                    home / key / "weights.pt", map_location="cpu", weights_only=True
                )
            )
            group.append(
                model.to(device=device, memory_format=torch.channels_last).eval()
            )
        models[arm] = group
    return models


@torch.inference_mode()
def predict(models: dict, x: np.ndarray, device: str = fit.DEVICE) -> np.ndarray:
    out = []
    for arm in net.MODES:
        group = models["lift" if arm == "rotated" else arm]
        if len(group) != len(net.SEEDS):
            raise ValueError("Missing a seasonal split")
        batch = torch.from_numpy(net.inputs(x, arm))
        pred = []
        for i in range(0, len(batch), fit.BATCH):
            v = (
                batch[i : i + fit.BATCH]
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
            )
            pred.append(
                torch.stack([model(v).sigmoid() for model in group]).mean(0).cpu()
            )
        out.append(torch.cat(pred).permute(0, 2, 3, 1).numpy())
    return np.stack(out, -1).astype("f2")


def method(inputs: str, weights: str) -> dict:
    return {
        "code": digest(Path(__file__)),
        "members": list(net.MODES),
        "dataset": inputs,
        "weights": weights,
        "labels": list(net.LABELS),
        "version": fit.policy(),
        "pairs": [list(a) for a in COMPARE],
        "cuts": list(CUTS),
        "metric": digest(Path(disc.__file__)),
    }


def read(fp: Path, pin: str, t: int, sig: str) -> tuple:
    if fp.is_symlink() or digest(fp) != pin:
        raise ValueError("Changed ensemble")
    with np.load(fp, allow_pickle=False) as z:
        s, h, p = z["site"], z["lead"], z["forecast"]
        if (
            p.shape != (data.N, 32, 32, len(net.LABELS), len(net.MODES))
            or p.dtype != np.float16
            or not np.all((p >= 0) & (p <= 1))
            or str(z["method"]) != sig
            or int(z["issue"]) != t
        ):
            raise ValueError("Invalid forecast")
    return s, h, p


def build(root: Path, inputs: str, weights: str) -> None:
    reader = data.Reader(root, GROUP, inputs)
    models = ensemble(root, weights)
    out = reader.folder / "forecasts"
    out.mkdir(exist_ok=True)
    sig = freeze(out / "method.json", method(inputs, weights))
    records = {}
    for j, t in enumerate(reader.issues, 1):
        s, h, x = reader.read(t)
        file = out / f"{t}.npz"
        if not file.exists():
            if shutil.disk_usage(root).free < 20 * 2**30:
                raise RuntimeError("Leave room for the M1")
            pred = predict(models, x)
            with file.with_suffix(".part").open("xb") as f:
                np.savez_compressed(
                    f, forecast=pred, site=s, lead=h, issue=t, method=sig
                )
            file.with_suffix(".part").replace(file)
        records[str(t)] = digest(file)
        a, b, _ = read(file, records[str(t)], t, sig)
        if not np.array_equal(a, s) or not np.array_equal(b, h):
            raise ValueError("Forecast and inputs unpaired")
        if j == 1 or j % 4 == 0:
            LOG.info("Native formation probabilities %d/%d", j, len(reader.issues))
    LOG.info(
        "Frozen native development %s",
        freeze(out / "receipt.json", {"files": records, "method": sig}),
    )


def terms(pred: np.ndarray, truth: np.ndarray, h: np.ndarray) -> tuple:
    """Counts for one task on one launch and one lead band."""
    if (
        pred.ndim != 4
        or not len(pred)
        or pred.shape[1:3] != (32, 32)
        or h.shape != (len(pred),)
        or truth.shape != (*pred.shape[:3], 2)
        or not np.all((pred >= 0) & (pred <= 1))
        or truth.dtype != np.uint8
        or np.any(truth[..., 1] > truth[..., 0])
        or np.any(truth > 16)
    ):
        raise ValueError("Inconsistent paired probabilities")
    m = pred.shape[-1]
    p = pred.reshape(-1, m).astype("d")
    n, y = truth.reshape(-1, 2).astype("d").T
    r = np.zeros((m, 8), "d")
    r[:, 0] = n.sum()
    r[:, 1] = y.sum()
    r[:, 2] = (p * n[:, None]).sum(0)
    r[:, 3] = ((1 - p) ** 2 * y[:, None] + p**2 * (n - y)[:, None]).sum(0)
    for u, v in zip(pred, truth, strict=True):
        r[:, 4:6] += disc.auc_terms(u.reshape(-1, m), v.reshape(-1, 2))[0]
    for k in np.unique(h):
        pick = h == k
        r[:, 6:8] += disc.auc_terms(
            pred[pick].reshape(-1, m), truth[pick].reshape(-1, 2)
        )[0]
    bins = []
    for vals in p.T:
        group = np.searchsorted(CUTS, vals, side="right") - 1
        bins.append(
            np.stack(
                [
                    np.bincount(group, weights=w, minlength=len(CUTS))
                    for w in (n, y, n * vals)
                ],
                -1,
            )
        )
    return r, np.stack(bins)


def per_issue(p: np.ndarray, y: np.ndarray, h: np.ndarray) -> tuple:
    counts, bins = [], []
    for _, low, high in disc.BANDS:
        mask = (h >= low) & (h <= high)
        for k in range(len(net.LABELS)):
            a, b = terms(p[mask, ..., k, :], y[mask, ..., 2 * k : 2 * k + 2], h[mask])
            counts.append(a)
            bins.append(b)
    return np.stack(counts), np.stack(bins)


def summarize(
    raw: np.ndarray, bins: np.ndarray, group: np.ndarray, draw: np.ndarray
) -> dict:
    if (
        raw.shape != (len(group), len(net.MODES), 8)
        or bins.shape != (len(group), len(net.MODES), len(CUTS), 3)
        or not np.allclose(bins.sum(2), raw[..., :3])
        or any((raw[:, :, k] != raw[:, :1, k]).any() for k in (0, 1, 5, 7))
    ):
        raise ValueError("Different scoring cells or pairs")
    n, y, p, error, within, site_pairs, across, hour_pairs = np.moveaxis(
        ld.combine(raw, group, draw), -1, 0
    )
    scores = (
        metrics.ratio(error, n),
        metrics.ratio(within, site_pairs),
        metrics.ratio(across, hour_pairs),
        metrics.ratio(p, n),
    )
    summary = {
        "cells": int(n[0, 0]),
        "wet": int(y[0, 0]),
        "site_pairs": int(site_pairs[0, 0]),
        "hour_pairs": int(hour_pairs[0, 0]),
        "bins": dict(zip(net.MODES, bins.sum(0).tolist(), strict=True)),
    }
    for name, values in zip(SCORES, scores, strict=True):
        summary[name] = {
            a + "-" + b: ld.paired(values[:, [net.MODES.index(a), net.MODES.index(b)]])
            for a, b in COMPARE
        }
    return summary


def score(root: Path, inputs: str, weights: str, pin: str) -> None:
    reader = data.Reader(root, GROUP, inputs)
    out = reader.folder / "forecasts"
    r = archive.read(out / "receipt.json", pin)
    if (
        archive.read(out / "method.json", r["method"]) != method(inputs, weights)
        or sorted(map(int, r["files"])) != reader.issues
    ):
        raise ValueError("Changed verification")
    # Verify the complete set before loading the first measured outcome.
    for t in reader.issues:
        read(out / f"{t}.npz", r["files"][str(t)], t, r["method"])
    records = []
    for j, t in enumerate(reader.issues, 1):
        s, h, p = read(out / f"{t}.npz", r["files"][str(t)], t, r["method"])
        a, b, y = reader.read(t, True)
        if not np.array_equal(a, s) or not np.array_equal(b, h):
            raise ValueError("Incorrect valid hours or sites")
        fp = out / f"{t}-numbers.json"
        if not fp.exists():
            values, parts = per_issue(p, y, h)
            freeze(
                fp,
                {
                    "issue": t,
                    "method": r["method"],
                    "frozen": pin,
                    "counts": values.tolist(),
                    "bins": parts.tolist(),
                },
            )
        card = archive.read(fp)
        if card["frozen"] != pin or card["method"] != r["method"] or card["issue"] != t:
            raise ValueError("Changed scoring rules")
        records.append(card)
        if j == 1 or j % 4 == 0:
            LOG.info("AUC by site and valid time %d/%d", j, len(reader.issues))
    groups, draw = surface_scores.records(np.asarray(reader.issues), draws=8000)
    values = np.asarray([d["counts"] for d in records])
    bins = np.asarray([d["bins"] for d in records])
    result = {
        "forecast": pin,
        "weeks": int(draw.shape[1]),
        "modes": list(net.MODES),
        "bins": list(CUTS),
        "issues": {str(t): digest(out / f"{t}-numbers.json") for t in reader.issues},
    }
    for j, (band, _, _) in enumerate(disc.BANDS):
        result[band] = {}
        for k, label in enumerate(net.LABELS):
            i = j * len(net.LABELS) + k
            result[band][label] = summarize(values[:, i], bins[:, i], groups, draw)
    LOG.info("Native comparison %s", freeze(out / "report.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("inputs")
    args.add_argument("weights")
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify")
    a = args.parse_args()
    torch.set_num_threads(1)
    if a.build:
        build(a.root, a.inputs, a.weights)
    else:
        score(a.root, a.inputs, a.weights, a.verify)
