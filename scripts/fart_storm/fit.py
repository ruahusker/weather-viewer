"""Run paired day-blocked validation and final training on the M5 GPU."""

from __future__ import annotations

import argparse
import logging
import math
import re
import time
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import (
    archive,
    cases,
    dataset,
    examples,
    network,
    signals,
    targets,
)

LOG = logging.getLogger(__name__)
ARMS = ("alone", "physics")
BATCH = 40
RATE = 0.002
MAX_GRAD = 2.0


def work(root: Path, tag: str) -> Path:
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", tag):
        raise ValueError("Invalid experiment tag")
    return root / "storm" / "training" / tag


def sources() -> dict:
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (cases, archive, signals, targets, examples, dataset, network)
    }


def specification(a: argparse.Namespace) -> dict:
    if not 0 <= a.spatial_weight <= 20:
        raise ValueError("Invalid spatial weight")
    groups = {
        "fit": examples.manifest(
            a.root, "fit", a.plan, a.labels, a.limit, a.sealed, a.positions
        )
    }
    if a.extra:
        groups["extra"] = examples.manifest(
            a.root, "extra", *a.extra[:2], 0, a.extra[2]
        )
    if (
        sorted(set(a.epochs)) != a.epochs
        or min(a.epochs) <= 0
        or max(a.epochs) > 50
        or not a.seeds
        or len(set(a.seeds)) != len(a.seeds)
    ):
        raise ValueError("Use unique checkpoints and seeds")
    if a.final and (not a.sealed or not a.extra or a.limit):
        raise ValueError("Final weights require both sealed fitting cohorts")
    split = examples.split(list(groups["fit"]["records"]), a.folds)
    return {
        "inputs": groups,
        "sources": sources(),
        "code": digest(Path(__file__)),
        "device": "mps",
        "torch": str(torch.__version__),
        "tag": a.tag,
        "arms": ARMS,
        "epochs": a.epochs,
        "seeds": a.seeds,
        "folds": a.folds,
        "final": a.final,
        "assignment": split,
        "rate": a.rate,
        "width": a.width,
        "drop": a.drop,
        "spatial_weight": a.spatial_weight,
        "batch": BATCH,
        "clip": MAX_GRAD,
        "pilot": bool(a.limit),
        "pilot_positions": a.positions,
        "r29a": cases.REF,
    }


def keys(settings: dict) -> list[tuple]:
    return list(
        product(
            [-1] if settings["final"] else range(settings["folds"]),
            settings["seeds"],
            ARMS,
        )
    )


def key(fold: int, seed: int, arm: str) -> str:
    if arm not in ARMS:
        raise ValueError("Unknown version")
    return f"fold{fold}-{seed}-{arm}"


def model(settings: dict, arm: str) -> network.Development:
    if arm not in ARMS:
        raise ValueError("Unknown network")
    return network.Development(
        arm == "physics", settings["width"], settings["drop"]
    ).to("mps", memory_format=torch.channels_last)


def schedule(k: int, n: int) -> float:
    progress = (k + 0.5) / n
    if progress < 0.06:
        return 0.25 + 0.75 * progress / 0.06
    return 0.15 + 0.85 * math.cos(0.5 * math.pi * (progress - 0.06) / 0.94) ** 2


def spatial_loss(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Favor accurate local differences in 30 km boxes within each scan.

    Pool fractional radar coverage, covered wet area and covered prediction
    together. Center each forecast under the same coverage. This is the
    spatial component of squared error, minus its constant target term.
    A uniform increase of the probabilities cannot improve this component.
    Keep the separate proper loss for absolute calibration and transitions.
    """
    if (
        p.ndim != 3
        or y.ndim != 4
        or y.shape[1] != len(targets.NAMES)
        or p.shape != y[:, 0].shape
    ):
        raise ValueError("Invalid probability or target grid")
    area = y[:, 0]
    total = torch.stack((area, y[:, 2], area * p), dim=1)
    weight, wet, expected = F.avg_pool2d(
        total, 5, stride=1, padding=2, count_include_pad=True
    ).unbind(1)
    mean = expected.sum((1, 2), keepdim=True) / weight.sum(
        (1, 2), keepdim=True
    ).clamp_min(1e-6)
    delta = expected / weight.clamp_min(1e-6) - mean
    loss = weight * delta.square() - 2 * wet * delta
    return loss.sum() / weight.sum().clamp_min(1e-6)


@torch.inference_mode()
def validate(net: network.Development, db: examples.Examples, rows: np.ndarray) -> dict:
    """Measured-area probabilistic errors. The unchanged r29a check uses actual maps."""
    if not len(rows):
        return {}
    net.eval()
    totals = []
    for i in range(0, len(rows), BATCH):
        ix = rows[i : i + BATCH]
        y = examples.tensor(db.y[ix])
        pred = network.prediction(net(examples.tensor(db.x[ix])))
        count = y[:, 0]
        p = pred[:, 1]
        a = y[:, 2]
        error = count * p.square() + a * (1 - 2 * p)
        keep = examples.tensor((db.lead[ix] >= 36).astype("f").reshape(-1, 1, 1, 1))[
            :, 0
        ]
        timing = []
        for j in range(2):
            w = y[:, 5 + 6 * j : 8 + 6 * j]
            wet = y[:, 8 + 6 * j : 11 + 6 * j]
            prob = pred[:, 12 + 3 * j : 15 + 3 * j]
            timing.append((w * prob.square() + wet * (1 - 2 * prob)).sum(dim=1))
        total = torch.stack(
            (
                count,
                a,
                count * p,
                error,
                keep * count,
                keep * error,
                *timing,
                y[:, 5:8].sum(dim=1),
                y[:, 11:14].sum(dim=1),
            )
        )
        totals.append(total.sum((1, 2, 3)))
    w, a, p, b, l, c, f, g, v, u = torch.stack(totals).sum(0).cpu().numpy().astype("d")
    if min(w, l, u, v) <= 0:
        raise ValueError("No measured validation support")
    return {
        "brier": b / w,
        "late": c / l,
        "event_rate": a / w,
        "probability": p / w,
        "fixed": f / v,
        "aligned": g / u,
    }


def train(
    settings: dict,
    method: str,
    db: examples.Examples,
    out: Path,
    fold: int,
    seed: int,
    arm: str,
) -> str:
    name = key(fold, seed, arm)
    folder = out / name
    folder.mkdir(exist_ok=True)
    done = folder / "record.json"
    if done.exists():
        report = archive.read(done)
        if (
            report["method"] != method
            or report["name"] != name
            or any(digest(folder / f) != h for f, h in report["files"].items())
        ):
            raise ValueError("Stale weights")
        return digest(done)
    train_ix, val_ix = db.indices(fold)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model(settings, arm)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=settings["rate"], weight_decay=0.015
    )
    start = time.monotonic()
    curve = []
    files = {}
    stop = max(settings["epochs"])
    per = math.ceil(len(train_ix) / BATCH)
    for epoch in range(1, stop + 1):
        net.train()
        count = 0
        losses = []
        order = rng.permutation(train_ix)
        for j, indices in enumerate(np.array_split(order, per)):
            optimizer.param_groups[0]["lr"] = settings["rate"] * schedule(
                (epoch - 1) * per + j, stop * per
            )
            optimizer.zero_grad(set_to_none=True)
            logits = net(examples.tensor(db.x[indices]))
            truth = examples.tensor(db.y[indices])
            loss = network.loss(logits, truth)
            if settings["spatial_weight"]:
                p20 = network.prediction(logits)[:, 1]
                loss = loss + settings["spatial_weight"] * spatial_loss(p20, truth)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD)
            losses.append(torch.stack((loss.detach(), norm.detach())))
            optimizer.step()
            count += len(indices)
        vals = torch.stack(losses).cpu().numpy()
        if count != len(train_ix) or not np.isfinite(vals).all():
            raise ValueError("Incomplete training or unstable gradient")
        record = {
            "epoch": epoch,
            "loss": float(vals[:, 0].mean()),
            "max_norm": float(vals[:, 1].max()),
        }
        if epoch in settings["epochs"]:
            record["validation"] = validate(net, db, val_ix)
            f = folder / f"epoch-{epoch}.pt"
            tmp = f.with_suffix(".part")
            torch.save(
                {
                    "weights": {
                        k: v.detach().cpu() for k, v in net.state_dict().items()
                    },
                    "method": method,
                    "name": name,
                    "epoch": epoch,
                },
                tmp,
            )
            tmp.replace(f)
            files[f.name] = digest(f)
        record["seconds"] = time.monotonic() - start
        curve.append(record)
        LOG.info(
            "%s %d/%d loss %.5f late Brier %s elapsed %.1fs",
            name,
            epoch,
            stop,
            record["loss"],
            round(record.get("validation", {}).get("late", -1), 7),
            record["seconds"],
        )
    report = {
        "name": name,
        "method": method,
        "curve": curve,
        "files": files,
        "parameters": network.parameters(net),
        "train": np.unique(db.issue[train_ix]).tolist(),
        "test": np.unique(db.issue[val_ix]).tolist(),
        "frames": [len(train_ix), len(val_ix)],
    }
    return freeze(done, report)


def run(a: argparse.Namespace) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Use the M5 Metal backend")
    settings = specification(a)
    folder = work(a.root, a.tag)
    folder.mkdir(exist_ok=True, parents=True)
    method = freeze(folder / "method.json", settings)
    LOG.info("Training %s on M5 %s", a.tag, method)
    db = examples.Examples.load(a.root, settings["inputs"], settings["folds"])
    files = {}
    for group in keys(settings):
        files[key(*group)] = train(settings, method, db, folder, *group)
    LOG.info(
        "Models %s", freeze(folder / "receipt.json", {"method": method, "files": files})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--plan", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--sealed")
    p.add_argument("--extra", nargs=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--positions",
        type=int,
        nargs="+",
        help="Ordered one-based 2025 pilot positions, used with --limit only",
    )
    p.add_argument("--final", action="store_true")
    p.add_argument("--width", default=24, type=int, choices=(8, 16, 24, 32))
    p.add_argument("--drop", default=0.08, type=float)
    p.add_argument("--spatial-weight", default=0.0, type=float)
    p.add_argument("--rate", default=RATE, type=float)
    p.add_argument("--seeds", nargs="+", type=int, default=[38, 219])
    p.add_argument("--epochs", nargs="+", type=int, default=[2, 4, 7, 10])
    p.add_argument("--folds", type=int, choices=(2, 3, 4), default=3)
    run(p.parse_args())
