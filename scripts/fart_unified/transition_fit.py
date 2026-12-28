"""Private MPS fitting on excluded-year FART forecasts with conditional echo labels.

Fit on 2020–23. Select an epoch on early 2024 and calibrate on later 2024.
Only the supervised trials open the preceding radar *labels*. The weather, wind
and two earlier forecasts are identical across the two runs.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    choices,
    lagged,
    lagged_short,
    path_model,
    region_fit,
    region_model,
    risk_fit,
    train,
    transition_archive,
    transport,
)
from scripts.fart_unified import transition_data as data
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net

LOG = logging.getLogger(__name__)
DEVICE = "mps"
BATCH = 96
EPOCHS = 12
PATIENCE = 3
GROUPS = {
    "transition": ("weather", "static", "advect", "shared", "both"),
    "transition-observed": ("observed",),
    "transition-path": path_model.ARMS,
}


def policy(trial: str, prior: str, radar: str | None) -> dict:
    if (
        trial not in GROUPS
        or (trial != "transition") != bool(radar)
        or len(prior) != 64
    ):
        raise ValueError("Need separate inventory for the observed label trial")
    return {
        "trial": trial,
        "arms": list(GROUPS[trial]),
        "device": DEVICE,
        "torch": str(torch.__version__),
        "batch": BATCH,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "seeds": list(net.SEEDS),
        "calibration_gap": 72,
        "change": region_fit.CHANGE,
        "years": [2020, 2023],
        "plan": src.PLAN,
        "parent": region_fit.PARENT,
        "archive": arrays.INPUTS["train"],
        "target": arrays.OUTCOMES["train"],
        "excluded": risk_fit.EXCLUDED,
        "prior": prior,
        "short": src.SHORT["train"],
        "additional_radar": radar,
        "grid": digest(grid.MASK_FILE),
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                net,
                path_model,
                data,
                src,
                arrays,
                choices,
                region_fit,
                region_model,
                lagged,
                lagged_short,
                transition_archive,
                transport,
                src.features,
            )
        },
    }


Predictor = net.Transition | path_model.Path


def network(arm: str) -> Predictor:
    if arm in path_model.ARMS:
        return path_model.Path(arm)
    return net.Transition(arm)


def restore(folder: Path, arm: str, seed: int, sig: str, pin: str) -> Predictor:
    home = folder / f"{arm}-{seed}"
    rec = archive.read(home / "receipt.json", pin)
    if (
        rec["method"] != sig
        or rec["seed"] != seed
        or rec["arm"] != arm
        or digest(home / "best.pt") != rec["weights"]
    ):
        raise ValueError("Mismatched weights")
    m = network(arm)
    m.load_state_dict(
        torch.load(home / "best.pt", map_location="cpu", weights_only=True)
    )
    return m.eval().requires_grad_(False)


def step(
    model: Predictor,
    d: data.Data,
    ids: np.ndarray,
    opt: torch.optim.Optimizer,
    epoch: int,
    rng: np.random.Generator,
    device: str = DEVICE,
) -> float:
    model.train()
    lr = 0.00009 + 0.00121 * (1 + math.cos(math.pi * (epoch - 1) / EPOCHS)) / 2
    for group in opt.param_groups:
        group["lr"] = lr
    batch = rng.permutation(ids)
    losses = []
    for j, i in enumerate(range(0, len(ids), BATCH)):
        which = batch[i : i + BATCH]
        x, h, y, c = d.take(which, device)
        opt.zero_grad(set_to_none=True)
        z = model(x, h)
        offset = region_model.SHIFTS[(j + epoch) % len(region_model.SHIFTS)]
        criterion = path_model.loss if model.arm in path_model.ARMS else net.loss
        loss = criterion(z, x, y, c, model.arm, offset)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        losses.append(loss.detach())
    result = float(torch.stack(losses).mean())
    if not np.isfinite(result):
        raise ValueError("Numerical instability")
    return result


@torch.inference_mode()
def assessment(
    model: Predictor, d: data.Data, ids: np.ndarray, device: str = DEVICE
) -> dict:
    model.eval()
    rows = []
    for i in range(0, len(ids), BATCH):
        x, h, y, c = d.take(ids[i : i + BATCH], device)
        z = model(x, h)
        if model.arm in path_model.ARMS:
            rows.append(path_model.stats(z, x, y, c))
        else:
            rows.append(net.stats(z, x, y, c, model.arm))
    # The two path arms condition on both flows. The four scores per
    # flow now refer to 00, 01, 10, 11 rather than lag-specific states.
    key = "both" if model.arm in path_model.ARMS else model.arm
    return net.selection(torch.cat(rows).cpu().numpy(), d.h[ids], key)


def fit(home: Path, d: data.Data, sig: str, arm: str, seed: int) -> str:
    folder = home / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    rec = folder / "receipt.json"
    if rec.exists():
        sha = digest(rec)
        restore(home, arm, seed, sig, sha)
        return sha
    ids, stop, _ = d.split()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = network(arm).to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0013, weight_decay=0.04)
    lo, best = math.inf, -1
    history = []
    start = time.monotonic()
    for k in range(EPOCHS + 1):
        obj = step(model, d, ids, opt, k, rng) if k else None
        check = assessment(model, d, stop)
        history.append({**check, "objective": obj})
        if check["loss"] < lo:
            lo, best = check["loss"], k
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                folder / "best.part",
            )
            (folder / "best.part").replace(folder / "best.pt")
        late = check["late"]
        LOG.info(
            "%s %d epoch %d loss %.7f late Brier %.7f soft33 %.5f best %d %.1fs",
            arm,
            seed,
            k,
            check["loss"],
            late["brier"],
            late["soft33"],
            best,
            time.monotonic() - start,
        )
        if k - best >= PATIENCE:
            break
    return freeze(
        rec,
        {
            "method": sig,
            "seed": seed,
            "arm": arm,
            "best": best,
            "history": history,
            "weights": digest(folder / "best.pt"),
        },
    )


def members(folder: Path, arm: str, sig: str, pins: dict, device: str = DEVICE) -> list:
    return [
        restore(folder, arm, s, sig, pins[f"{arm}-{s}"]).to(
            device, memory_format=torch.channels_last
        )
        for s in net.SEEDS
    ]


@torch.inference_mode()
def ensemble(models: list, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    if not models:
        return region_model.odds(x[:, 1:2]).expand(-1, net.PREDICT, -1, -1)
    return region_model.odds(
        torch.stack([m(x, h)[:, : net.PREDICT].sigmoid() for m in models]).mean(0)
    )


@torch.inference_mode()
def calibrate(
    d: data.Data, ids: np.ndarray, models: list, arm: str, device: str = DEVICE
) -> dict:
    # One scale and intercept for the entire weather response at a given
    # range. Apply the same transformation to every lag, including unknown.
    out = []
    for i in range(0, len(ids), BATCH):
        x, h, y, _ = d.take(ids[i : i + BATCH], device)
        z = ensemble(models, x, h)
        p = (
            path_model.expected(z, x)
            if arm in path_model.ARMS
            else net.expected(z, x, arm)
        )
        _, _, n, b = region_model.compact(y)
        out.append(tuple(t.cpu().numpy() for t in (region_model.odds(p), n, b)))
    values = tuple(np.concatenate(a) for a in zip(*out, strict=True))
    h = d.h[ids]
    cal = {}
    for name, lo, hi in net.RANGES:
        use = (h >= lo) & (h <= hi)
        cal[name] = region_fit.scaling(*(v[use] for v in values))
    return cal


def run(root: Path, prior: str, radar: str | None, paired: bool = False) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Use the Mac GPU")
    lagged.setup()
    trial = (
        "transition-path"
        if paired
        else "transition-observed"
        if radar
        else "transition"
    )
    dest = train.folder(root, trial)
    dest.mkdir(parents=True, exist_ok=True)
    sig = freeze(dest / "method.json", policy(trial, prior, radar))
    d = data.load(root, prior, radar, paired=paired)
    parts = d.split()
    counts = [len(a) for a in parts]
    LOG.info("Training, stop and calibration %s", counts)
    pins = {}
    for seed in net.SEEDS:
        for arm in GROUPS[trial]:
            pins[f"{arm}-{seed}"] = fit(dest, d, sig, arm, seed)
    cal = {"initial": calibrate(d, parts[2], [], "weather")}
    for arm in GROUPS[trial]:
        models = members(dest, arm, sig, pins)
        cal[arm] = calibrate(d, parts[2], models, arm)
        LOG.info("Calibration %s late %s", arm, cal[arm]["late"])
    LOG.info(
        "%s trained %s",
        trial,
        freeze(
            dest / "receipt.json",
            {"method": sig, "models": pins, "calibration": cal, "counts": counts},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("prior")
    ap.add_argument("--radar")
    ap.add_argument("--paired", action="store_true")
    a = ap.parse_args()
    run(a.root, a.prior, a.radar, a.paired)
