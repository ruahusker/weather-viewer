"""Compare spatial reconstructions using held-out weeks of development days."""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np
import torch

from . import echo_background as model
from . import echo_metrics as metrics
from . import echo_texture as texture
from .echo_scores import NGRID, OUT, cases, choose, predictions, save, slices
from .storm_model import LEVELS, map_intensity

LOG = logging.getLogger(__name__)
STRENGTH = (0.0, 0.45, 0.80, 1.1, 1.45, 1.85, 2.25)


def add(
    hist: np.ndarray,
    event: np.ndarray,
    confidence: np.ndarray,
    y: np.ndarray,
) -> None:
    """Accumulate counts only for measured pixels."""
    bins = np.floor((1 + np.log10(np.maximum(confidence, 1e-6)) / 5) * NGRID)
    bins = bins.clip(0, NGRID - 1).astype("i4")
    for j in range(3):
        use = np.isfinite(y[:, j])
        ids, truth = bins[use, j], y[use, j]
        for k, level in enumerate(LEVELS):
            hist[j, k] += np.bincount(ids[:, k], minlength=NGRID)
            event[j, k] += np.bincount(ids[truth >= level, k], minlength=NGRID)


def trial(pilot: bool) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    directory = OUT.with_name("echo_continental_v3_pilot") if pilot else OUT
    networks = model.read_models(directory, pilot=pilot)
    response = model.read_response(directory)
    stats, info = {}, {}
    shape = (len(STRENGTH), 3, 12, 3, len(LEVELS), NGRID)
    obs, total = np.zeros(shape), np.zeros(shape)
    for case in cases("development", info, pilot):
        if case["issue"] // 168 % 4 == 0:
            continue
        rank = texture.cloud_rank(case["x"])
        for m, (p, _) in enumerate(predictions(networks, case["x"], response[case["h"] - 1])):
            for j, strength in enumerate(STRENGTH):
                if m == 1 and j:
                    continue
                key = (j, m, case["h"] - 1)
                add(total[key], obs[key], texture.ordered(p, rank, strength), case["y"])
    cuts = np.stack([choose(a, b) for a, b in zip(obs, total, strict=True)])
    cuts[:, 1] = cuts[0, 1]
    np.save(directory / "trial-cuts.npy", cuts, allow_pickle=False)
    del obs, total
    leads = []
    check = {}
    for case in cases("development", check, pilot):
        if case["issue"] // 168 % 4:
            continue
        h = case["h"]
        y = case["y"]
        leads.extend([h] * len(case["sizes"]))
        rank = texture.cloud_rank(case["x"])
        for m, (p, _) in enumerate(predictions(networks, case["x"], response[h - 1])):
            for j, strength in enumerate(STRENGTH):
                if m == 1 and j:
                    continue
                z = texture.ordered(p, rank, strength)
                fields = map_intensity(z, cuts[j, m, h - 1])
                fields[:, 1] = np.minimum(fields[:, 0], fields[:, 1])
                for a in slices(case["sizes"]):
                    i, k = case["row"][a], case["col"][a]
                    near = texture.neighborhood(i, k, fields[a])
                    for w in (0, 0.35) if j else (0,):
                        values = texture.smooth(fields[a], near, w)
                        name = f"{m}-{strength:.2f}-{w:.2f}"
                        stats.setdefault(name, []).append(metrics.counts(i, k, y[a], values, p[a]))
    if check != info:
        raise ValueError("Development archive changed during trial")
    summary = {}
    for key, values in stats.items():
        summary[key] = metrics.groups(np.stack(values), np.array(leads))
        row = summary[key]["1-12"]["reflectivity"]["20"]
        LOG.info(
            "%s 20 dBZ CSI %.4f FSS %.4f bias %.3f edges %.3f actual %.3f",
            key,
            row["csi"],
            row["fss_33km"],
            row["bias"],
            row["forecast_edges"],
            row["observed_edges"],
        )
    save(directory / "trial.json", {"info": info, "summary": summary})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    trial(parser.parse_args().pilot)
