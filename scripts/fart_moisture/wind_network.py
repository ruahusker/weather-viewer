"""Estimate directional reliability and the mean error vector on ASOS winds.

Fit cosine, sine and hit probability jointly. Only train on observations
where both directions have a meaning. Confidence always refers to the
unmodified heading. Keep the 2026 verification reports unopened.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.fart_moisture import wind_fit as ref
from scripts.fart_moisture import wind_frame as wind
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SIZES = ("lead", "speed", "initial", "balance", "regime")
BATCH = 8192
SEED = 285341
THRESHOLD = np.pi / 4
BINS = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])


class Network(nn.Module):
    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        if inputs < 1 or not 0 <= hidden <= 128:
            raise ValueError("Invalid wind architecture")
        self.body = (
            nn.Sequential(
                nn.Linear(inputs, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 3),
            )
            if hidden
            else nn.Linear(inputs, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def width(names: list[str], group: str) -> int:
    return 1 if group == "lead" else ref.length(names, group)


def data(root: Path, ops: wind.Frame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    predictors, labels = [], []
    columns = None
    for year in range(2020, 2025):
        f = ref.data.read(root, year)
        wind_obs = ref.data.reports(year, f.valid, f.ids[f.home])[..., 2:4]
        difference = wind.error(f.values[:, -1][:, f.home, 2:4], wind_obs)
        for sl, x, names in ref.batches(f, ops, f.home):
            if columns is not None and names != columns:
                raise ValueError("Changed predictor ordering")
            columns = names
            ok = np.isfinite(difference[sl])
            predictors.append(x[ok])
            labels.append(ref.target(difference[sl][ok]).astype("f"))
    if not columns:
        raise ValueError("No training reports")
    return np.concatenate(predictors), np.concatenate(labels), columns


def train(
    x: np.ndarray,
    y: np.ndarray,
    hidden: int,
    device: str,
    epochs: int,
    seed: int = SEED,
) -> tuple[Network, np.ndarray, np.ndarray]:
    if (
        x.ndim != 2
        or y.shape != (len(x), 3)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or epochs < 1
    ):
        raise ValueError("Invalid training data")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").astype("f").clip(0.00001)
    xx = torch.from_numpy(((x - mean) / sd).clip(-6, 6)).to(device)
    yy = torch.from_numpy(y).to(device)
    net = Network(x.shape[-1], hidden).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.006 if hidden else 0.027, weight_decay=0.035
    )
    for epoch in range(epochs):
        ids = rng.permutation(len(x)).astype("i4")
        if epoch == max(1, epochs - 2):
            opt.param_groups[0]["lr"] *= 0.35
        for start in range(0, len(ids), BATCH):
            ix = torch.from_numpy(ids[start : start + BATCH]).long().to(device)
            v = yy.index_select(0, ix)
            out = net(xx.index_select(0, ix))
            loss = nn.functional.mse_loss(
                out[:, :2], v[:, :2]
            ) + nn.functional.binary_cross_entropy_with_logits(out[:, 2], v[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.cpu().eval(), mean, sd


@torch.no_grad()
def predict(
    state: tuple[Network, np.ndarray, np.ndarray], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    net, mean, sd = state
    if mean.shape != sd.shape or mean.shape[0] > x.shape[-1] or np.any(sd <= 0):
        raise ValueError("Missing network normalization")
    z = ((x[..., : len(mean)] - mean) / sd).clip(-6, 6).astype("f")
    result = net(torch.from_numpy(z))
    c, s = np.moveaxis(result[..., :2].numpy(), -1, 0)
    p = result[..., 2].sigmoid().numpy()
    turn = np.arctan2(s, c.clip(0.30)).clip(-ref.LIMIT, ref.LIMIT)
    if not np.isfinite(turn).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite wind output")
    return turn, p


def reliability(angle: np.ndarray, p: np.ndarray) -> np.ndarray:
    if (
        angle.shape != p.shape
        or angle.ndim != 2
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected aligned probabilities")
    a = np.isfinite(angle)
    measured = abs(angle) <= THRESHOLD
    i, j = np.nonzero(a)
    k = len(BINS) - 1
    which = np.searchsorted(BINS[1:-1], p[i, j], side="right") + k * i
    return np.stack(
        [
            np.bincount(which, weights=w, minlength=k * len(p)).reshape(-1, k)
            for w in (None, p[i, j], measured[i, j])
        ],
        -1,
    )


def main(
    root: Path,
    dest: Path,
    groups: list[str],
    hidden: int,
    device: str,
    epochs: int,
    seed: int = SEED,
) -> None:
    if (
        dest.exists()
        or len(set(groups)) != len(groups)
        or any(k not in SIZES for k in groups)
    ):
        raise ValueError("Fresh destination and unique wind methods required")
    stamp = time.monotonic()
    ids, _ = ref.data.history.stations()
    ops = wind.Frame.build(ref.coordinates(ref.catalog()["surface"])[ids])
    x, y, names = data(root, ops)
    if x.shape[0] != 1022117:
        raise ValueError("Changed direction reports")
    members = {}
    arrays = {}
    for method in groups:
        n = width(names, method)
        state = train(x[:, :n], y, hidden, device, epochs, seed)
        net, mean, sd = state
        members[method] = state
        arrays[method + "_mean"] = mean
        arrays[method + "_sd"] = sd
        for k, v in net.state_dict().items():
            arrays[method + "_" + k] = v.numpy()
        LOG.info(
            "fitted %s %d columns %s hidden %d epochs %d elapsed %.1fs",
            method,
            n,
            device,
            hidden,
            epochs,
            time.monotonic() - stamp,
        )
    del x, y
    f = ref.data.read(root, 2025)
    truth = ref.data.reports(2025, f.valid, f.ids[f.home])[..., 2:4]
    forecast = f.values[:, -1][:, f.home, 2:4]
    methods = ["forecast", *groups]
    minimum = [0.0, 15.0]
    stats = []
    reliability_tables = []
    for sl, b, layout in ref.batches(f, ops, f.home):
        if names != layout:
            raise ValueError("Changed station layout")
        original = wind.error(forecast[sl], truth[sl])
        details = []
        tables = []
        for m in methods:
            if m == "forecast":
                turn = np.zeros_like(original)
                p = turn + 0.5
            else:
                turn, p = predict(members[m], b)
            details.append(
                np.stack(
                    [ref.totals(forecast[sl], truth[sl], turn, p, h) for h in minimum],
                    1,
                )
            )
            tables.append(reliability(original, p))
        stats.append(np.stack(details, 1))
        reliability_tables.append(np.stack(tables, 1))
    meta = {
        "seed": seed,
        "code": sha(Path(__file__)),
        "scores": sha(Path(ref.__file__)),
        "frame": sha(Path(wind.__file__)),
        "layers": hidden,
        "epochs": epochs,
        "device": device,
        "source": ref.data.TRAINING,
        "names": names,
    }
    with dest.with_suffix(".part").open("wb") as out:
        np.savez_compressed(
            out,
            stats=np.concatenate(stats),
            reliability=np.concatenate(reliability_tables),
            bins=BINS,
            valid=f.valid,
            lead=f.lead,
            methods=methods,
            columns=ref.STATS,
            minimum=minimum,
            meta=json.dumps(meta, allow_nan=False),
            **arrays,
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--groups", nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    torch.set_num_threads(1)
    main(a.root, a.dest, a.groups, a.hidden, a.device, a.epochs, a.seed)
