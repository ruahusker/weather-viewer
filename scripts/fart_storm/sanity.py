"""Disposable M5 data-path check on one 2025 launch. No checkpoint or skill estimate."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import (
    cases,
    dataset,
    examples,
    network,
    radar,
    signals,
    targets,
)

LOG = logging.getLogger(__name__)


def check_day(root: Path, plan: str, issue: int) -> tuple:
    info = cases.load(root, "fit", plan)
    work = radar.locations(root, "fit", info)
    x, v, checks = dataset.prepare_inputs(root, info, plan, issue)
    scans = {}
    keys = cases.pairs(info, issue)
    obs = np.full(x.shape[:2] + (128, 128), np.nan, "f")
    labels = []
    for i, (s, h) in enumerate(keys):
        at = tuple(info["centers"][s])
        for k in range(3):
            t = issue + h + k
            answer = observed(work[s, t], s, t, at, h + k)
            if answer is not None:
                stamp, sha, target = answer
                if stamp in scans:
                    raise ValueError("Repeated scan")
                scans[stamp] = sha
                obs[i, k] = target
        labels.append(targets.make(obs[i], v[i], at))
    y = np.stack(labels)
    if len(scans) < 0.90 * len(keys) * 3:
        raise ValueError("Wait for the issue to be collected")
    for j, mask in enumerate((np.isfinite(obs), obs >= 5, obs >= 20, obs >= 35)):
        if not np.array_equal(mask.sum((2, 3)), 4 * y[..., j].sum((2, 3))):
            raise ValueError("Bad measurement footprint")
    with np.load(root / f"storm/fit/control/{issue}.npz") as z:
        dry = z["dry"]
    report = {
        "inputs": checks,
        "scans": len(scans),
        "cells": int(np.isfinite(obs).sum()),
        "wet": int((obs >= 20).sum()),
        "dry_hits_in_truth": int(((obs >= 20) & dry).sum()),
        "targets": dict(
            zip(
                targets.NAMES, y.sum(axis=(0, 1, 2, 3), dtype="d").tolist(), strict=True
            )
        ),
    }
    keep = y[..., 0].sum((2, 3)) > 0
    return x[keep], y[keep], report


def smoke(x: np.ndarray, y: np.ndarray, full: bool) -> list:
    torch.manual_seed(9)
    net = network.Development(full).to("mps", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    rng = np.random.default_rng(222)
    report = []
    start = time.monotonic()
    for epoch in range(4):
        net.train()
        losses = []
        for batch in np.array_split(rng.permutation(len(x)), 9):
            opt.zero_grad(set_to_none=True)
            logits = net(examples.tensor(x[batch]))
            loss = network.loss(logits, examples.tensor(y[batch]))
            losses.append(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        score = float(torch.stack(losses).mean().item())
        if not np.isfinite(score):
            raise ValueError("Nonfinite gradient")
        report.append(score)
        LOG.info(
            "Physical %s epoch %d loss %.6f elapsed %.2fs",
            full,
            epoch + 1,
            score,
            time.monotonic() - start,
        )
    net.eval()
    with torch.no_grad():
        p = network.prediction(net(examples.tensor(x[:12])))
        if (
            not torch.isfinite(p).all().item()
            or not torch.all((p[:, 0] >= p[:, 1]) & (p[:, 1] >= p[:, 2])).item()
        ):
            raise ValueError("Non-nested thresholds")
    if report[-1] >= report[0]:
        raise ValueError("Check training")
    return report


def run(root: Path, plan: str, issue: int) -> None:
    x, y, a = check_day(root, plan, issue)
    LOG.info(
        "%d frames, %d cells, %d wet, %d excluded by the old support",
        len(y),
        a["cells"],
        a["wet"],
        a["dry_hits_in_truth"],
    )
    scores = {s: smoke(x, y, s == "physics") for s in ("alone", "physics")}
    files = {
        m.__name__: digest(Path(m.__file__))
        for m in (signals, targets, dataset, network, examples)
    }
    folder = root / "storm/fit/sanity"
    folder.mkdir(exist_ok=True)
    out = folder / f"{issue}.json"
    if not out.exists():
        LOG.info(
            "Sanity %s",
            freeze(
                out,
                {
                    **a,
                    "plan": plan,
                    "loss": scores,
                    "sources": files,
                    "issue": issue,
                    "code": digest(Path(__file__)),
                },
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", required=True)
    p.add_argument("--issue", type=int, required=True)
    args = p.parse_args()
    run(args.root, args.plan, args.issue)
