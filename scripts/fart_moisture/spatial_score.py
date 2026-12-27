"""Evaluate on development dates and cache only model probabilities for the map replay."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import spatial_fit as fit
from scripts.fart_moisture import spatial_net as net
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def load(root: Path, mode: str, device: str, pilot: bool = False) -> tuple[list, dict]:
    models = []
    receipts = {}
    for seed in fit.SEEDS[:1] if pilot else fit.SEEDS:
        path = root / ("pilot" if pilot else "fits") / f"{mode}-{seed}.pt"
        receipt = json.loads(path.with_suffix(".json").read_text())
        data = torch.load(path, weights_only=True, map_location="cpu")
        meta = data["metadata"]
        if (
            meta["code"] != fit.code()
            or receipt["sha256"] != sha(path)
            or meta != receipt["metadata"]
            or meta["seed"] != seed
            or meta["pilot"] != pilot
            or meta["mode"] != mode
            or not pilot
            and (
                meta["data"] != fit.RECORDS["train"][1]
                or meta["epochs"] != fit.EPOCHS
                or meta["batch"] != fit.BATCH
            )
        ):
            raise ValueError(f"Unrecognized spatial fit {path}")
        m = net.EchoField(mode)
        m.load_state_dict(data["state"])
        models.append(
            m.eval()
            .requires_grad_(False)
            .to(device=device, memory_format=torch.channels_last)
        )
        receipts[path.name] = receipt["sha256"]
    return models, receipts


@torch.inference_mode()
def probability(models: list, arguments: tuple) -> np.ndarray:
    p = net.bounded(torch.stack([m(*arguments).sigmoid() for m in models]).mean(0))
    return p.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def scores(predicted: np.ndarray, labels: np.ndarray, counts: np.ndarray) -> dict:
    # Statistics are per 3 km observation. The measured 15 km fraction is
    # the sufficient statistic for evaluating a constant local probability.
    if (
        predicted.shape != labels.shape
        or predicted.shape[:-1] != counts.shape[:-1]
        or counts.shape[-1] != 1
    ):
        raise ValueError("Incorrect pixel weights or probability grid")
    result = np.zeros((8, 4), float)
    for i in range(0, len(predicted), 64):
        s = slice(i, i + 64)
        y = labels[s].astype(float).reshape(-1, 8)
        p = predicted[s].astype(float).reshape(-1, 8)
        w = counts[s].astype(float).reshape(-1, 1)
        if (
            not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
            or np.any(p[:, 4:] < p[:, :4])
            or np.any(p[:, 1:4] > p[:, :3])
            or np.any(p[:, 5:] > p[:, 4:7])
        ):
            raise ValueError("Invalid echo probability")
        y[:, :4] = np.rint(y[:, :4] * w) / np.maximum(w, 1)
        result[:, 0] += w.sum()
        result[:, 1] += (y * w).sum(0)
        result[:, 2] += (p * w).sum(0)
        result[:, 3] += ((p * p + (1 - 2 * p) * y) * w).sum(0)
    if result[0, 0] < 1:
        raise ValueError("No observations")
    result[:, 1:] /= result[:, 0:1]
    return dict(zip(net.HEADS, result.tolist(), strict=True))


def dev(root: Path, device: str, pilot: bool = False) -> None:
    start = time.monotonic()
    dataset = fit.read(root, "train" if pilot else "dev", pilot)
    out = root / ("pilot-dev" if pilot else "pred-dev")
    out.mkdir(exist_ok=True)
    data = {
        "split": dataset.split,
        "digest": dataset.digest,
        "models": {},
        "scores": {},
        "code": fit.code(),
    }
    layer = {}
    for mode in net.MODES:
        models, receipts = load(root, mode, device, pilot)
        data["models"].update(receipts)
        predicted = np.empty(dataset.labels.shape, "f")
        for j in range(0, len(dataset), fit.BATCH):
            s = slice(j, j + fit.BATCH)
            predicted[s] = probability(models, dataset.batch(s, device))
        layer[mode] = predicted[..., :4].astype("f2")
        splits = {}
        for key, mask in {
            "all": dataset.index[:, 1] > 0,
            "late": dataset.index[:, 1] >= 36,
            "early": dataset.index[:, 1] <= 24,
        }.items():
            if not mask.any():
                continue
            value = scores(predicted[mask], dataset.labels[mask], dataset.weight[mask])
            splits[key] = value
            LOG.info(
                "%s %s %.7f %.7f %.7f %.1fs",
                mode,
                key,
                *[value[k][-1] for k in net.HEADS[:3]],
                time.monotonic() - start,
            )
        data["scores"][mode] = splits
    data["saved"] = {}
    for name in np.unique(dataset.names):
        mask = dataset.names == name
        path = out / f"{name}.npz"
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                site=name,
                index=dataset.index[mask],
                **{k: v[mask] for k, v in layer.items()},
            )
        path.with_suffix(".part").replace(path)
        data["saved"][path.name] = sha(path)
    (out / "scores.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    a = p.parse_args()
    torch.set_num_threads(2)
    dev(a.root, a.device, a.pilot)
