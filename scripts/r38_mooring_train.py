"""Forecast hourly pressure tendencies and the evolving horizontal gradient.

Hourly measurements, one hour behind each issue. No future covariates.
Use all time windows within training years and a chronological separate
development year. Keep the original externally reserved calendar closed.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_mooring as bu
from pipeline.plains import pacific_obs as stations

LOG = logging.getLogger(__name__)


def read(root: Path, year: int, stride: int = 3, start: int = 36) -> tuple:
    if not 2011 <= year <= 2025 or start < max(bu.LAGS) or stride < 1:
        raise ValueError("Outside marine development archive")
    base = root / "marine-track"
    d = root / "obs" if year >= 2021 else base
    with np.load(d / f"moorings-{year}.npz") as obs:
        if list(obs["stations"]) != list(stations.SITES):
            raise ValueError("Mismatched station list")
        measurements = obs["obs"]
        first = int(obs["first"])
    idx = np.arange(start, len(measurements) - bu.LEADS, stride)
    history = measurements[idx[:, None] - np.array(bu.LAGS)]
    y = measurements[idx[:, None] + np.arange(1, bu.LEADS + 1)].transpose(0, 2, 1, 3)
    hours = first + idx
    sensors = {}
    if year >= 2021:
        with np.load(base / f"sensors-{year}.npz") as f:
            sensors = dict(f)
    x = bu.prepare(history, hours, bu.remote_sensing(hours, sensors))
    return x, y, hours, history


def tables(root: Path, years: range, device: str, stride: int) -> tuple:
    ins, outs = [], []
    for yr in years:
        a, b, *_ = read(root, yr, stride)
        ins.append(a)
        outs.append(b)
    return tuple(torch.from_numpy(np.concatenate(t)).to(device) for t in (ins, outs))


def mask(x: Tensor, obs: Tensor) -> Tensor:
    anchor = (x[:, :, 3:6] > 0.5) & (x[:, :, 3:4] > 0.5)
    return torch.isfinite(obs) & anchor[:, :, None, :]


def graph_links(device: str) -> Tensor:
    # Score measured pressure contrasts on links shorter than 300 km.
    dist = np.linalg.norm(bu.distance(), axis=-1)
    i, j = np.where(np.triu((dist > 0) & (dist <= 300)))
    return torch.as_tensor(np.stack([i, j]), dtype=torch.long, device=device)


def objective(
    x: Tensor, z: Tensor, obs: Tensor, links: Tensor, contrast: float
) -> Tensor:
    v = mask(x, obs)
    lead = torch.arange(1, 19, device=z.device, dtype=torch.float32)[None, None, :]
    error = torch.where(v, z - torch.nan_to_num(obs), 0)
    dp = error[..., 0] / torch.sqrt(lead + 1)
    dw = error[..., 1:] / 6
    # More weight on low or rapidly falling pressure at the *start* of the forecast.
    p = x[:, :, 0] * 12 + 1013.25
    change = x[:, :, 6] * 1.1 * 2**0.5
    wt = (
        1
        + 1.4 * torch.sigmoid((1004 - p) / 2)
        + 0.65 * torch.sigmoid((change - 0.8) * 3)
    )

    def huber(a: Tensor) -> Tensor:
        return F.smooth_l1_loss(a, torch.zeros_like(a), beta=0.45, reduction="none")

    main = wt[:, :, None] * (huber(dp) + 0.42 * huber(dw).sum(-1))
    i, j = links.unbind(0)
    r = v[..., 0]
    shared = r.index_select(1, i) & r.index_select(1, j)
    diff = dp.index_select(1, i) - dp.index_select(1, j)
    grad_loss = (huber(diff) * shared).sum() / shared.sum().clamp_min(1)
    return main.sum() / ((wt[:, :, None] * r).sum().clamp_min(1)) + contrast * grad_loss


def obscure(x: Tensor, rng: np.random.Generator) -> Tensor:
    """Drop whole stations, individual passes and occasionally the five blind IDs."""
    a = np.ones(x.shape, "f")
    missing = rng.random(x.shape[:2]) < 0.12
    missing |= (rng.random((len(x), 1)) < 0.2) & bu.HOLD[None]
    a[:, :, : 6 * len(bu.LAGS)] *= ~missing[:, :, None]
    pos = x.shape[-1] - bu.SENSOR
    for _, n, _ in bu.EXTRA:
        a[:, :, pos : pos + n + 2] *= rng.random((len(x), 1, 1)) > 0.18
        pos += n + 2
    return x * torch.from_numpy(a).to(x.device)


@torch.inference_mode()
def metrics(net: bu.Graph, dev: tuple, links: Tensor, *, withhold: bool) -> dict:
    net.eval()
    x, obs = dev
    if withhold:
        x = x.clone()
        x[:, np.flatnonzero(bu.HOLD), : 6 * len(bu.LAGS)] = 0
    pred = torch.cat([net(chunk) for chunk in x.split(128)])
    ok = mask(x, obs)
    error = torch.where(ok, pred - torch.nan_to_num(obs), 0)
    w = torch.linalg.vector_norm(error[..., 1:], dim=-1)
    dp = error[..., 0]
    i, j = links.unbind(0)
    diff = dp.index_select(1, i) - dp.index_select(1, j)
    valid = ok[..., 0]
    paired = valid.index_select(1, i) & valid.index_select(1, j)
    low = ((x[:, :, 0] * 12 + 1013.25) < 1005)[:, :, None] & valid

    def avg(a: Tensor, v: Tensor) -> float:
        return float((a.abs() * v).sum() / v.sum().clamp_min(1))

    # Persistence at the same lagged anchor is kept as a simple check.
    persistence = x[:, :, 0, None] * 12 + 1013.25 - torch.nan_to_num(obs[..., 0])
    return {
        "n": int(valid.sum()),
        "p": avg(dp, valid),
        "low": avg(dp, low),
        "wind": avg(w, ok[..., 1:].all(-1)),
        "gradient": avg(diff, paired),
        "persistence": avg(persistence, valid),
        "value": avg(dp, valid)
        + 0.5 * avg(diff, paired)
        + 0.3 * avg(dp, low)
        + 0.15 * avg(w, ok[..., 1:].all(-1)),
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("name")
    a.add_argument("--first", type=int, default=2011, choices=range(2011, 2025))
    a.add_argument("--width", type=int, default=64)
    a.add_argument("--device", default="mps")
    a.add_argument("--seed", type=int, default=3862)
    a.add_argument("--stride", type=int, default=3)
    a.add_argument("--epochs", type=int, default=14)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--contrast", type=float, default=0.45)
    a.add_argument("--omit-sat", action="store_true")
    opt = a.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    start = time.monotonic()
    output = opt.root / "work" / opt.name
    output.mkdir(parents=True, exist_ok=False)
    train = tables(opt.root, range(opt.first, 2025), opt.device, opt.stride)
    dev = tables(opt.root, range(2025, 2026), opt.device, 12)
    LOG.info(
        "Train %s hours dev %s in %.1f seconds",
        len(train[0]),
        len(dev[0]),
        time.monotonic() - start,
    )
    graph = bu.Graph(opt.width, omit_sat=opt.omit_sat).to(opt.device)
    (output / "settings.json").write_text(
        json.dumps(vars(opt), default=str, indent=2, allow_nan=False)
    )
    links = graph_links(opt.device)
    optimizer = torch.optim.AdamW(graph.parameters(), lr=0.0016)
    steps = len(train[0]) // opt.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps * opt.epochs, eta_min=0.00004
    )
    history = []
    best, selected = float("inf"), 0
    for epoch in range(1, opt.epochs + 1):
        total = torch.zeros((), device=opt.device)
        graph.train()
        for j, q in enumerate(
            rng.permutation(len(train[0]))[: steps * opt.batch].reshape(-1, opt.batch)
        ):
            ids = torch.from_numpy(q).to(opt.device)
            x, y = (a.index_select(0, ids) for a in train)
            x = obscure(x, rng)
            optimizer.zero_grad(set_to_none=True)
            z = graph(x)
            loss = objective(x, z, y, links, opt.contrast)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(graph.parameters(), 1.5)
            optimizer.step()
            schedule.step()
            total += loss.detach()
            if epoch == 1 and (j == 0 or (j + 1) % 100 == 0):
                LOG.info(
                    "Step %s/%s loss %.5f %.1fs",
                    j + 1,
                    steps,
                    float(total) / (j + 1),
                    time.monotonic() - start,
                )
        valid = metrics(graph, dev, links, withhold=True)
        full = metrics(graph, dev, links, withhold=False)
        value = valid["value"] + 0.3 * full["value"]
        mean = float(total) / steps
        if not np.isfinite(value + mean):
            raise ValueError("Nonfinite station training")
        if value < best:
            best, selected = value, epoch
            tmp = output / "saving.pt"
            torch.save(
                {
                    "version": bu.VERSION,
                    "sites": list(stations.SITES),
                    "epoch": epoch,
                    "omit_sat": opt.omit_sat,
                    "width": opt.width,
                    "model": {k: v.cpu() for k, v in graph.state_dict().items()},
                },
                tmp,
            )
            tmp.replace(output / "graph.pt")
        history.append(
            {
                "epoch": epoch,
                "loss": mean,
                "dev": valid,
                "full": full,
                "selected": selected,
            }
        )
        (output / "epochs.json").write_text(
            json.dumps(history, allow_nan=False, indent=2)
        )
        LOG.info(
            "Epoch %d loss %.4f all %.3f withheld P %.3f low %.3f wind %.3f gradient %.3f chosen %d in %.1fs",
            epoch,
            mean,
            full["p"],
            valid["p"],
            valid["low"],
            valid["wind"],
            valid["gradient"],
            selected,
            time.monotonic() - start,
        )
        if epoch >= selected + 4:
            break


if __name__ == "__main__":
    main()
