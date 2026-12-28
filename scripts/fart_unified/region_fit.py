"""Private M5 training of separate regional coverage and placement forecasts.

Train only on past excluded-year first-stage forecasts. Use early 2024 to
choose an epoch, a three-day buffer, then later 2024 for calibration alone.
The inherited networks have used 2024, so these are development decisions.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

from pipeline.plains import extended_grid as grid
from pipeline.plains.observations import hour
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    choices,
    crossfit,
    daily,
    features,
    orography,
    risk_fit,
    train,
)
from scripts.fart_unified import region_model as net

LOG = logging.getLogger(__name__)
DEVICE = "mps"
BATCH = 112
EPOCHS = 12
PATIENCE = 3
CHANGE = hour(datetime(2024, 7, 1, tzinfo=UTC))
PARENT = "c5f52c125248d195b44749c6584729f61deed6a60d344b23fe61d3e46e95194b"
GROUPS = {
    "regional": ("plain", "rank", "scale"),
    "regional-wide": ("wide", "terrain", "both"),
}


def inputs(x: np.ndarray, row: choices.Pair, rotated: bool = False) -> np.ndarray:
    a = net.weather(x, row.p, row.mask)
    geo = orography.inputs(x, row.s, rotated)
    d = np.concatenate([a, geo], -1)
    if d.shape != (len(x), 32, 32, net.TOTAL) or not np.isfinite(d).all():
        raise ValueError("Bad regional features")
    return d


@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor
    h: np.ndarray
    year: np.ndarray
    end: np.ndarray

    def split(self) -> tuple:
        idx = np.flatnonzero(self.year < 2024)
        stop = np.flatnonzero((self.year == 2024) & (self.end < CHANGE))
        adjust = np.flatnonzero(
            (self.year == 2024) & (self.end - self.h >= CHANGE + 72)
        )
        if (
            len(idx) != 13257
            or len(self.h) != 16865
            or not np.isin(self.year, crossfit.YEARS).all()
            or min(len(stop), len(adjust)) < 1500
            or np.any((self.h < 13) | (self.h > 60))
            or self.end[idx].max() >= self.end[stop].min()
            or self.end[stop].max() + 72 >= self.end[adjust].min()
        ):
            raise ValueError("Unexpected data split")
        return idx, stop, adjust

    def take(self, ids: np.ndarray, device: str = DEVICE) -> tuple:
        key = torch.from_numpy(ids)
        return (
            self.x.index_select(0, key)
            .to(device=device, dtype=torch.float32)
            .permute(0, 3, 1, 2),
            self.y.index_select(0, key).to(device),
        )


def load(root: Path) -> Data:
    start = time.monotonic()
    refs = choices.Daily(root, "train", PARENT)
    meta = archive.read(refs.folder / "method.json", refs.rec["method"])
    if meta["guidance"] != risk_fit.EXCLUDED or refs.rec["counts"][0] != 16865:
        raise ValueError("Require full excluded-year training archive")
    launches = arrays.Forecasts(root, "train")
    labels = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    n = 16865
    x = np.empty((n, 32, 32, net.TOTAL), "f2")
    y = np.empty((n, 128, 128), "u1")
    h, year, end = np.empty((3, n), "i4")
    i = 0
    for j, t in enumerate(refs.issues, 1):
        row = refs.get(t)
        case = choices.aligned(launches.get(t), row)
        a = slice(i, i + len(row.h))
        x[a] = inputs(case, row)
        y[a] = net.targets(daily.labels(launches.home / "outcomes", labels, row))
        h[a] = row.h
        year[a] = arrays.training_split(t, row.h)
        end[a] = int(t) + row.h.astype("i4")
        i += len(row.h)
        if j % 400 == 0 or j == len(refs.issues):
            LOG.info("Loaded %d/%d %.1fs", i, n, time.monotonic() - start)
    if i != n:
        raise ValueError("Missing launch")
    return Data(torch.from_numpy(x), torch.from_numpy(y), h, year, end)


def policy(trial: str) -> dict:
    return {
        "trial": trial,
        "variants": list(GROUPS[trial]),
        "seeds": list(net.SEEDS),
        "batch": BATCH,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "torch": str(torch.__version__),
        "device": DEVICE,
        "data": PARENT,
        "guidance": risk_fit.EXCLUDED,
        "years": [2020, 2023],
        "change": CHANGE,
        "calibration_gap": 72,
        "inputs": arrays.INPUTS["train"],
        "labels": arrays.OUTCOMES["train"],
        "terrain": digest(grid.ELEVATION),
        "grid": digest(grid.MASK_FILE),
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (net, orography, arrays, features, choices, daily, net.risk)
        },
    }


def selection(rows: np.ndarray, lead: np.ndarray) -> dict:
    if rows.shape != (len(lead), 9) or not np.isfinite(rows).all():
        raise ValueError("Bad held-out scores")

    def calc(use: np.ndarray) -> dict:
        a, w, p, b, r, c, s, k, q = rows[use].astype("d").sum(0)
        if min(a, w, s, q) <= 0:
            raise ValueError("Insufficient selection weather")
        return {
            "loss": float((b + 0.5 * r) / a + 0.025 * (2.0 - c / s - k / q)),
            "observed": float(w / a),
            "predicted": float(p / a),
            "point": float(b / a),
            "region": float(r / a),
            "soft33": float(c / s),
            "soft99": float(k / q),
        }

    early = calc(lead <= 35)
    late = calc(lead > 35)
    return {
        "loss": 0.7 * late["loss"] + 0.3 * early["loss"],
        "early": early,
        "late": late,
    }


@torch.inference_mode()
def assess(model: net.Rank, d: Data, ids: np.ndarray) -> dict:
    model.eval()
    rows = []
    for i in range(0, len(ids), BATCH):
        x, y = d.take(ids[i : i + BATCH])
        rows.append(net.stats(model(x), y))
    return selection(torch.cat(rows).cpu().numpy(), d.h[ids])


def restore(home: Path, variant: str, seed: int, sig: str, pin: str) -> net.Rank:
    p = home / f"{variant}-{seed}"
    r = archive.read(p / "receipt.json", pin)
    if (
        r["method"] != sig
        or r["variant"] != variant
        or r["seed"] != seed
        or digest(p / "best.pt") != r["weights"]
    ):
        raise ValueError("Changed model")
    m = net.Rank(variant)
    m.load_state_dict(torch.load(p / "best.pt", weights_only=True, map_location="cpu"))
    return m.eval().requires_grad_(False)


def epoch(
    m: net.Rank,
    d: Data,
    ids: np.ndarray,
    opt: torch.optim.Optimizer,
    k: int,
    rng: np.random.Generator,
) -> float:
    m.train()
    lr = 0.00009 + 0.00131 * (1 + math.cos(math.pi * (k - 1) / EPOCHS)) / 2
    for group in opt.param_groups:
        group["lr"] = lr
    losses = []
    order = rng.permutation(ids)
    for j, i in enumerate(range(0, len(ids), BATCH)):
        x, y = d.take(order[i : i + BATCH])
        opt.zero_grad(set_to_none=True)
        v = net.objective(m(x), y, m.variant, net.SHIFTS[(j + k) % len(net.SHIFTS)])
        v.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.5)
        opt.step()
        losses.append(v.detach())
    result = float(torch.stack(losses).mean())
    if not np.isfinite(result):
        raise ValueError("Unstable fit")
    return result


def fit(home: Path, d: Data, sig: str, arm: str, seed: int) -> str:
    p = home / f"{arm}-{seed}"
    p.mkdir(exist_ok=True)
    rec = p / "receipt.json"
    if rec.exists():
        pin = digest(rec)
        restore(home, arm, seed, sig, pin)
        return pin
    ids, stop, _ = d.split()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    m = net.Rank(arm).to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0014, weight_decay=0.04)
    least = math.inf
    best = 0
    history = []
    start = time.monotonic()
    for k in range(EPOCHS + 1):
        training = epoch(m, d, ids, opt, k, rng) if k else None
        state = assess(m, d, stop)
        state["training"] = training
        history.append(state)
        if state["loss"] < least:
            least = state["loss"]
            best = k
            torch.save(
                {key: v.detach().cpu() for key, v in m.state_dict().items()},
                p / "best.part",
            )
            (p / "best.part").replace(p / "best.pt")
        LOG.info(
            "%s %d epoch %02d loss %.7f late %.7f best %d %.1fs",
            arm,
            seed,
            k,
            state["loss"],
            state["late"]["loss"],
            best,
            time.monotonic() - start,
        )
        if k - best >= PATIENCE:
            break
    return freeze(
        rec,
        {
            "method": sig,
            "variant": arm,
            "seed": seed,
            "history": history,
            "best": best,
            "weights": digest(p / "best.pt"),
        },
    )


@torch.inference_mode()
def ensemble(models: list, x: torch.Tensor) -> tuple:
    if not models:
        return net.priors(x)
    raw = [m(x) for m in models]
    return tuple(
        net.odds(torch.stack([z.sigmoid() for z in vals]).mean(0))
        for vals in zip(*raw, strict=True)
    )


def scaling(z: np.ndarray, n: np.ndarray, hits: np.ndarray) -> dict:
    """Temperature and bias with a small penalty toward unadjusted logits."""
    if (
        z.shape != n.shape
        or z.shape != hits.shape
        or not np.isfinite(z).all()
        or np.any(n < hits)
        or np.any(hits < 0)
        or min(hits.sum(), (n - hits).sum()) <= 0
    ):
        raise ValueError("Need wet and clear measurements")
    # Compress the objective onto a fixed grid of logits to avoid repeated
    # scans of several million observations in the optimizer.
    idx = np.rint((z.ravel().clip(-12, 12) + 12) * 512).astype("i4")
    a, b = (np.bincount(idx, weights=w.ravel(), minlength=12289) for w in (n, hits))
    aa = a > 0
    x = np.linspace(-12, 12, len(a))[aa]
    a, b = a[aa], b[aa]
    initial = np.array([1.0, 0.0])

    def objective(v: np.ndarray) -> tuple:
        s = x * v[0] + v[1]
        loss = (a * np.logaddexp(0, s) - b * s).sum() / a.sum() + 0.0001 * np.sum(
            (v - initial) ** 2
        )
        r = (a * expit(s) - b) / a.sum()
        grad = np.array([r @ x, r.sum()]) + 0.0002 * (v - initial)
        return float(loss), grad

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.25, 3.0), (-3.0, 3.0)],
        options={"gtol": 1.0e-8},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Unstable temperature fit")

    def summary(v: np.ndarray) -> list:
        p = expit(v[0] * x + v[1])
        return [
            float((a * p).sum() / a.sum()),
            float((a * p**2 + (1 - 2 * p) * b).sum() / a.sum()),
        ]

    return {
        "coefficients": result.x.tolist(),
        "count": int(a.sum()),
        "truth": float(b.sum() / a.sum()),
        "before": summary(initial),
        "after": summary(result.x),
    }


def calibrate(z: torch.Tensor, lead: np.ndarray, arm: dict, key: str) -> torch.Tensor:
    vals = np.array([arm[k][key]["coefficients"] for k in ("early", "late")], "f")
    scale = torch.as_tensor(vals[(lead > 35).astype(int)], device=z.device)
    return z * scale[:, 0, None, None] + scale[:, 1, None, None]


@torch.inference_mode()
def calibration(d: Data, adjust: np.ndarray, models: list) -> dict:
    records = []
    for j in range(0, len(adjust), BATCH):
        x, y = d.take(adjust[j : j + BATCH])
        z, r = ensemble(models, x)
        _, _, n, b = net.compact(y)
        records.append(
            [v.cpu().numpy() for v in (z, n, b, r, net.grouped(n), net.grouped(b))]
        )
    values = tuple(np.concatenate(a) for a in zip(*records, strict=True))
    early = d.h[adjust] <= 35
    return {
        name: {
            "point": scaling(*(a[ok] for a in values[:3])),
            "region": scaling(*(a[ok] for a in values[3:])),
        }
        for name, ok in (("early", early), ("late", ~early))
    }


def run(root: Path, trial: str) -> None:
    torch.set_num_threads(1)
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 MPS required")
    home = train.folder(root, trial)
    home.mkdir(exist_ok=True)
    sig = freeze(home / "method.json", policy(trial))
    d = load(root)
    idx, stop, adjust = d.split()
    LOG.info(
        "Forecast frames for fit/stop/calibration %d/%d/%d",
        len(idx),
        len(stop),
        len(adjust),
    )
    pins = {}
    for seed in net.SEEDS:
        for arm in GROUPS[trial]:
            pins[f"{arm}-{seed}"] = fit(home, d, sig, arm, seed)
    cal = {"baseline": calibration(d, adjust, [])}
    for arm in GROUPS[trial]:
        models = [
            restore(home, arm, s, sig, pins[f"{arm}-{s}"]).to(
                DEVICE, memory_format=torch.channels_last
            )
            for s in net.SEEDS
        ]
        cal[arm] = calibration(d, adjust, models)
        LOG.info("Calibrated %s late region %s", arm, cal[arm]["late"]["region"])
    LOG.info(
        "Regional trained %s",
        freeze(
            home / "receipt.json",
            {
                "method": sig,
                "models": pins,
                "calibration": cal,
                "counts": [len(idx), len(stop), len(adjust)],
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial", choices=GROUPS)
    a = p.parse_args()
    run(a.root, a.trial)
