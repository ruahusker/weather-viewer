"""Fit light convolutional occurrence models on 2025 only.

Each issue receives predictions from networks withheld from that month and
the surrounding two days. For the following year, average over all folds.
Never select epochs, features, or weights with later-year radar observations.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.plains.observations import instant
from scripts.fart_analysis import cell_data, cell_issue, cell_metrics
from scripts.fart_analysis import cell_inputs as inputs
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import tracked_score

LOG = logging.getLogger(__name__)
DEV = "eecca7ce34eb75813a8518107d7b334f8650a2d1cb1ba9203f71b801295661ce"
WEIGHTS = (4, 18, 3)
SEEDS = (209, 726)
FOLDS = 4
EPOCHS = 10
WIDTHS = inputs.WIDTHS


def load(root: Path, part: str, pin: str) -> dict:
    d = root / "patches" / part
    if digest(d / "receipt.json") != pin:
        raise ValueError("Unknown predictor receipt")
    r = read(d / "receipt.json")
    a = cell_issue.load(d / "inputs.npz", r["inputs"])
    if (
        digest(d / "method.json") != r["method"]
        or read(d / "method.json")["predictors"] != digest(Path(inputs.__file__))
        or str(a["method"]) != r["method"]
        or a["x"].shape != (len(a["key"]), 64, 32, 32)
        or len(set(a["key"])) != len(a["key"])
        or not np.isfinite(a["x"]).all()
    ):
        raise ValueError("Invalid 3 km inputs")
    return a


def outcome(truth: np.ndarray) -> np.ndarray:
    # Supervise exact echo fractions and whether a discrete peak is nearby.
    mask = np.isfinite(truth)
    pts = cell_metrics.peaks(truth, mask, 35)
    peaks = np.zeros_like(mask, dtype="u1")
    if len(pts):
        peaks[tuple((pts / 3).astype(int).T)] = 1
    r, c = np.ogrid[-7:8, -7:8]
    nearby = cv2.dilate(peaks, (r * r + c * c <= 49).astype("u1"))
    v = np.stack((truth >= 20, truth >= 35, nearby * mask, mask)).astype("f")
    pooled = inputs.reduce_grid(v)
    pooled[:3] /= np.maximum(pooled[3], 1 / 9)
    return pooled


def supervision(root: Path, a: dict) -> np.ndarray:
    p = root / "early/development"
    y = p / "observed-2574/labels.json"
    pred = p / "sharpen-2574/receipt.json"
    if (
        digest(y) != tracked_score.DEV
        or digest(pred) != cell_data.FORECASTS["development"]
        or read(y)["prediction"] != digest(pred)
    ):
        raise ValueError("Unrecognized training archive")
    labels = read(y)["records"]
    forecasts = read(pred)["files"]
    if labels.keys() != forecasts.keys() or set(a["key"]) != set(forecasts):
        raise ValueError("Incomplete training set")
    targets = []
    for i, k in enumerate(a["key"]):
        row = cell_issue.load(pred.parent / k, forecasts[k])
        obs = cell_issue.load(y.parent / k, labels[k])
        issue, h = int(a["issue"][i]), int(a["lead"][i])
        if (
            int(obs["verified"]) != issue + h
            or instant(issue + h).year != 2025
            or str(obs["source"]) != forecasts[k]
            or int(row["issue"]) != issue
            or int(row["lead"]) != h
            or str(row["site"]) != a["site"][i]
        ):
            raise ValueError("Time or site mismatch")
        valid = row["mask"] & row["eligible"]
        actual = tracked_score.image(
            row, np.where(valid, obs["measured"][:, 0], np.nan), np.nan
        )
        targets.append(outcome(actual))
    return np.stack(targets)


def partition(valid: np.ndarray, fold: int) -> tuple:
    groups = np.array([(instant(int(t)).month - 1) % FOLDS for t in valid])
    excluded = groups == fold
    if not excluded.any() or not 0 <= fold < FOLDS:
        raise ValueError("Missing season")
    nearest = np.abs(valid[:, None] - np.unique(valid[excluded])).min(1)
    train = np.flatnonzero(nearest > 48)
    if len(train) == 0:
        raise ValueError("No separated issues")
    return train, np.flatnonzero(excluded)


def network() -> nn.Sequential:
    # Identical parameter shapes and initialization in every ablation.
    return nn.Sequential(
        nn.Conv2d(64, 24, 1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 3, 1),
    )


def fit(x: torch.Tensor, y: torch.Tensor, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = network().to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.04)
    weight = torch.tensor(WEIGHTS, dtype=x.dtype, device=x.device)[None, :, None, None]
    count = len(x)
    for epoch in range(EPOCHS):
        if epoch == 7:
            optimizer.param_groups[0]["lr"] = 0.0008
        for batch in np.array_split(
            generator.permutation(count), int(np.ceil(count / 24))
        ):
            idx = torch.as_tensor(batch, device=x.device)
            optimizer.zero_grad(set_to_none=True)
            target = y.index_select(0, idx)
            logits = model(x.index_select(0, idx))
            loss = F.binary_cross_entropy_with_logits(
                logits, target[:, :3], pos_weight=weight, reduction="none"
            )
            mask = target[:, 3:]
            objective = (loss * mask).sum() / (3 * mask.sum().clamp_min(1))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def probability(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    adjustment = torch.tensor(WEIGHTS, dtype=x.dtype, device=x.device).log()[
        None, :, None, None
    ]
    prob = (
        torch.cat([torch.sigmoid(model(batch) - adjustment) for batch in x.split(48)])
        .cpu()
        .numpy()
    )
    if not np.isfinite(prob).all():
        raise ValueError("Nonfinite cell probability")
    return prob


def tensor(a: dict, group: str, device: str) -> torch.Tensor:
    x = a["x"].astype("f")
    x[:, WIDTHS[group] :] = 0.0
    return torch.from_numpy(x).to(device)


def train(root: Path, device: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out = root / "patches/fit"
    out.mkdir(exist_ok=True)
    a = load(root, "development", DEV)
    y = supervision(root, a)
    method = freeze(
        out / "recipe.json",
        {
            "code": digest(Path(__file__)),
            "training": DEV,
            "targets": tracked_score.DEV,
            "maps": digest(Path(inputs.__file__)),
            "cores": digest(Path(cell_metrics.__file__)),
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "folds": FOLDS,
            "inputs": WIDTHS,
            "device": device,
            "torch": str(torch.__version__),
        },
    )
    weights = {}
    forecasts = {}
    target = torch.from_numpy(y).to(device)
    valid = a["issue"] + a["lead"]
    folds = [partition(valid, k) for k in range(FOLDS)]
    start = time.monotonic()
    LOG.info("Training on %d cases from %d valid hours", len(y), len(set(valid)))
    for group in WIDTHS:
        x = tensor(a, group, device)
        dst = out / group
        dst.mkdir(exist_ok=True)
        predictions = np.full_like(y[:, :3], np.nan)
        for k, (tr, te) in enumerate(folds):
            train_x = x.index_select(0, torch.as_tensor(tr, device=device))
            train_y = target.index_select(0, torch.as_tensor(tr, device=device))
            test_x = x.index_select(0, torch.as_tensor(te, device=device))
            ensemble = []
            for seed in SEEDS:
                f = dst / f"{k}-{seed}.pt"
                if f.exists():
                    saved = torch.load(f, map_location="cpu", weights_only=True)
                    if saved["method"] != method or saved["name"] != str(
                        f.relative_to(out)
                    ):
                        raise ValueError("Stale fit")
                    model = network()
                    model.load_state_dict(saved["state"])
                    model.to(device).eval()
                else:
                    model = fit(train_x, train_y, seed + 17 * k)
                    torch.save(
                        {
                            "method": method,
                            "name": str(f.relative_to(out)),
                            "state": model.state_dict(),
                        },
                        f.with_suffix(".part"),
                    )
                    f.with_suffix(".part").replace(f)
                weights[str(f.relative_to(out))] = digest(f)
                ensemble.append(probability(model, test_x))
            predictions[te] = np.mean(ensemble, axis=0)
            LOG.info(
                "%s fold %d %d/%d %.1fs",
                group,
                k,
                len(tr),
                len(te),
                time.monotonic() - start,
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Uncovered validation block")
        f = dst / "out-of-fold.npz"
        if not f.exists():
            with f.with_suffix(".part").open("wb") as stream:
                np.savez(stream, method=method, key=a["key"], p=predictions)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as saved:
            if (
                str(saved["method"]) != method
                or not np.array_equal(saved["key"], a["key"])
                or not np.allclose(saved["p"], predictions, atol=2.0e-6)
            ):
                raise ValueError("Out-of-fold drift")
        forecasts[group] = digest(f)
        brier = (
            ((predictions - y[:, :3]) ** 2 * y[:, 3:]).sum((0, 2, 3)) / y[:, 3:].sum()
        ).round(6)
        LOG.info("%s blocked probability MSE %s", group, brier)
    LOG.info(
        "Fit %s",
        freeze(
            out / "receipt.json",
            {"method": method, "weights": weights, "validation": forecasts},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    a = p.parse_args()
    train(a.root, a.device)
