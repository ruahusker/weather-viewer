"""Predict incidence, area and development before consulting radar outcomes."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays, train
from scripts.fart_unified import network as net

LOG = logging.getLogger(__name__)
NAMES = ("p5", "p20", "p35", "organized", "develop", "persist")
BATCH = 128


def load_models(directory: Path, pin: str) -> tuple:
    rec = read(directory / "receipt.json", pin)
    meta = read(directory / "method.json", rec["method"])
    if (
        digest(Path(net.__file__)) != meta["network"]
        or digest(Path(train.__file__)) != meta["source"]
        or digest(Path(arrays.__file__)) != meta["data"]
        or tuple(meta["columns"]) != arrays.CHANNELS
        or arrays.INPUTS["train"] != meta["inputs"]
        or arrays.OUTCOMES["train"] != meta["labels"]
    ):
        raise ValueError("Unknown training procedure")
    group = defaultdict(list)
    for entry in meta["configs"]:
        cfg = train.Fit(**entry)
        group[f"{cfg.source}-{cfg.heads}"].append(
            train.restore(directory, cfg.name, rec["models"][cfg.name], rec["method"])
        )
    if (
        sum(map(len, group.values())) != len(rec["models"])
        or len(set(map(len, group.values()))) != 1
    ):
        raise ValueError("Inconsistent ensemble")
    return group, meta


def check(p: np.ndarray) -> None:
    if (
        p.shape[-1] != len(NAMES)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or np.any(p[..., 1:3] > p[..., :2])
    ):
        raise ValueError("Inconsistent probabilities")


@torch.inference_mode()
def predict(
    x: torch.Tensor, h: torch.Tensor, members: list
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average members in probability space. Quantify only what switching weights adds."""
    merged = []
    change = []
    for model in members:
        p, raw = model(x, h)
        merged.append(torch.cat((net.exceedance(p), p[:, 4:]), dim=1))
        if raw.shape[1] == 3:
            weights = net.routing(h) - net.routing(h - 1)
            delta = ((raw[:, :, 2] + raw[:, :, 3]) * weights[:, :, None, None]).sum(1)
        else:
            delta = torch.zeros_like(p[:, 0])
        change.append(delta)
    values = torch.stack(merged).mean(0).permute(0, 2, 3, 1)
    diff = torch.stack(change).mean(0).abs().flatten(1)
    return values, torch.stack([diff.mean(1), diff.max(1).values], -1)


def execute(
    models: dict, r: arrays.Launch, device: str
) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    changes = []
    for i in range(0, len(r.leads), BATCH):
        x = (
            torch.from_numpy(r.data[i : i + BATCH])
            .to(device=device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
        )
        h = torch.from_numpy(r.leads[i : i + BATCH].astype("f")).to(device)
        pred, step = zip(
            *(predict(x, h, values) for values in models.values()), strict=True
        )
        rows.append(torch.stack(pred, 1).cpu().numpy().astype("f2"))
        changes.append(torch.stack(step, 1).cpu().numpy())
    result = np.concatenate(rows)
    change = np.concatenate(changes)
    check(result)
    if not np.isfinite(change).all() or np.any(
        change[(r.leads <= 4) | ((r.leads > 8) & (r.leads <= 15)) | (r.leads > 21)] != 0
    ):
        raise ValueError("Switch outside configured overlap")
    return result, change


def run(root: Path, trial: str, pin: str, groups: list[str], more: str | None) -> None:
    torch.set_num_threads(1)
    device = "mps"
    directory = train.folder(root, trial)
    models, meta = load_models(directory, pin)
    early = meta["radar"][0] == "initial"
    if not early and not more and "development" in groups:
        raise ValueError("Full trial requires the frozen daily radar archive")
    for members in models.values():
        for item in members:
            item.to(device, memory_format=torch.channels_last)
    for group in groups:
        if group not in ("development", "extra", "fit"):
            raise ValueError("2024 and 2025 comparisons only")
        corpus = arrays.Forecasts(root, group, {"development": more} if more else None)
        dest = directory / group
        dest.mkdir(exist_ok=True)
        method = freeze(
            dest / "method.json",
            {
                "code": digest(Path(__file__)),
                "models": pin,
                "arms": list(models),
                "inputs": arrays.INPUTS[group],
                "radar": corpus.pin,
                "daily_short_only": early,
                "group": group,
                "outputs": list(NAMES),
            },
        )
        files = {}
        start = time.monotonic()
        for k, t in enumerate(corpus.issues, 1):
            file = dest / f"{t}.npz"
            batch = corpus.get(t)
            if not file.exists():
                if shutil.disk_usage(root).free < 24 * 2**30:
                    raise RuntimeError("Storage pressure")
                if early:
                    # Only archived short-range inputs are allowed for this first comparison.
                    batch.data[batch.leads > 12, :, :, net.SKY :] = 0
                p, delta = execute(models, batch, device)
                with file.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f,
                        issue=t,
                        site=batch.sites,
                        lead=batch.leads,
                        method=method,
                        p=p,
                        delta=delta,
                    )
                file.with_suffix(".part").replace(file)
            with np.load(file, allow_pickle=False) as z:
                if (
                    str(z["method"]) != method
                    or int(z["issue"]) != t
                    or not np.array_equal(z["site"], batch.sites)
                    or not np.array_equal(z["lead"], batch.leads)
                    or z["p"].shape
                    != (len(batch.leads), len(models), 32, 32, len(NAMES))
                ):
                    raise ValueError("Changed prediction order")
                check(z["p"])
            files[str(t)] = digest(file)
            if k == 1 or k == len(corpus.issues) or k % 50 == 0:
                LOG.info(
                    "%s %d/%d %.1fs",
                    group,
                    k,
                    len(corpus.issues),
                    time.monotonic() - start,
                )
        LOG.info(
            "%s predictions %s",
            group,
            freeze(dest / "receipt.json", {"method": method, "files": files}),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    parser.add_argument("groups", nargs="+", choices=("development", "extra", "fit"))
    parser.add_argument("--pin", required=True)
    parser.add_argument("--radar")
    args = parser.parse_args()
    run(args.root, args.trial, args.pin, args.groups, args.radar)
