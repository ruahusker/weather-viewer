"""Train and validate PlainsNet with disjoint chronological segments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import Tensor
from torch.nn import functional as F

from .accelerator import portable, thermal_backoff, training_device
from .archive import ROOT, catalog
from .coverage import HORIZON, NATIONAL
from .network import A_SCALE, PlainsNet, batch
from .observations import hour, instant
from .records import (
    GAUGE_QC,
    History,
    coordinates,
    gauge_targets,
    target_ids,
    temperature_normals,
    training_surface,
    upper_history,
)

LOG = logging.getLogger(__name__)
VALID_LEADS = np.array([1, 3, 6, 12, 18, 24, 30, 36, 42, 48])
if NATIONAL:
    VALID_LEADS = np.r_[VALID_LEADS, 54, 60]
if HORIZON == 84:
    VALID_LEADS = np.r_[VALID_LEADS, 63, 66, 69, 72, 75, 78, 81, 84]
MODEL_VERSION = {48: 1, 60: 2, 84: 3}[HORIZON]


def site_signature() -> str:
    return hashlib.sha256(json.dumps(catalog(), sort_keys=True).encode()).hexdigest()


def build(normals: np.ndarray, **kwargs) -> PlainsNet:
    sites = catalog()
    return PlainsNet(coordinates(sites["surface"]), coordinates(sites["balloons"]), normals, **kwargs)


def transfer_regional(net: PlainsNet, source: Path, split: int, end: int) -> dict:
    """Warm-start the next horizon, then train every lead against observations.

    Climatology and geometry are recomputed. New time knots initially inherit
    the last learned knot. None of these initial values are used for inference
    without training on the additional hours and balloon cycles.
    """
    if not NATIONAL:
        raise ValueError("Transfer is only available for the national domain")
    previous = torch.load(source, map_location="cpu", weights_only=True)
    extended = HORIZON == 84
    registry = catalog() if extended else json.loads(Path(__file__).with_name("sites.json").read_text())
    signature = hashlib.sha256(json.dumps(registry, sort_keys=True).encode()).hexdigest()
    metadata = previous["metadata"]
    if (
        previous["version"] != MODEL_VERSION - 1
        or metadata.get("horizon", 48) != (60 if extended else 48)
        or previous["inventory"] != signature
        or metadata.get("gauge_qc") != GAUGE_QC
        or metadata["split"] > split
        or metadata["end"] > end
        or previous["depth"] != net.depth
        or bool(previous.get("evolve")) != (net.evolution is not None)
        or bool(previous.get("adaptive")) != net.adaptive
    ):
        raise ValueError("Wrong starting network or chronological split")
    prior = previous["state"]
    current = net.state_dict()
    if set(prior) != set(current):
        raise ValueError("Wrong network architecture")
    for key, value in current.items():
        if key == "normals":
            continue
        src = prior[key]
        if key == "upstream.phase":
            src = torch.cat((src, src[-1:].expand(2 if extended else 1, -1, -1, -1)))
        if key in {"upstream.steer.3.weight", "upstream.steer.3.bias"}:
            old = src.reshape(6, 6 if extended else 5, 2, *src.shape[1:])
            new = old[:, -1:].expand(6, 2 if extended else 1, 2, *src.shape[1:])
            src = torch.cat((old, new), dim=1).reshape_as(value)
        if src.shape != value.shape or not torch.isfinite(src).all():
            raise ValueError(f"Invalid transfer for {key}")
        current[key] = src
    net.load_state_dict(current, strict=True)
    return {
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "original_step": metadata["step"],
        "start": metadata["start"],
        "split": metadata["split"],
        "end": metadata["end"],
        "inventory": signature,
    }


def save(net: PlainsNet, path: Path, meta: dict) -> None:
    """Atomic portable checkpoint. Runtime always reads with weights_only."""
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "state": portable(net.state_dict()),
            "metadata": meta,
            "inventory": site_signature(),
            "version": MODEL_VERSION,
            "depth": net.depth,
            "dropout": net.dropout,
            "upstream": net.upstream is not None,
            "adaptive": net.adaptive,
            "evolve": net.evolution is not None,
        },
        tmp,
    )
    tmp.replace(path)


def restore(path: Path) -> tuple[PlainsNet, dict]:
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["version"] != MODEL_VERSION or saved["inventory"] != site_signature():
        raise ValueError("Wrong model or observation site inventory")
    net = build(
        saved["state"]["normals"].numpy(),
        depth=saved["depth"],
        dropout=saved["dropout"],
        upstream=saved.get("upstream", False),
        adaptive=saved.get("adaptive", False),
        evolve=saved.get("evolve", False),
    )
    net.load_state_dict(saved["state"])
    return net.eval(), saved["metadata"]


def event6(history: History, hours: np.ndarray, leads: np.ndarray, q: np.ndarray) -> np.ndarray:
    """A measurable hour within the previous six hours. Never train a partial window."""
    ti = hours[:, None] + leads - history.start
    obs = history.surface[ti[:, :, None, None] - np.arange(6)[:, None], q, 8]
    valid = np.isfinite(obs).all(axis=2) & (leads[:, :, None] >= 6)
    return np.where(valid, (obs >= 0.01).any(axis=2), np.nan).astype(np.float32)


def components(f: Tensor, truth: Tensor, a: Tensor, profile: Tensor, wet6: Tensor, lead: Tensor) -> Tensor:
    """Robust multi-task loss. Missing observations contribute no loss."""
    h = lead[:, :, None].float()
    uncertainty = torch.sqrt(0.06 + h / (h + 10.0))
    base = truth[..., [0, 1, 2, 3, 4, 5, 6, 9, 10]]
    valid = torch.isfinite(base)
    err = f[..., :9] - base.nan_to_num()
    norm = err / f.new_tensor([8.0, 9.0, 7.0, 7.0, 5.0, 7.0, 6.0, 37.0, 2.0])
    norm = norm / (0.25 + uncertainty.unsqueeze(-1))
    # Smooth-L1 is less sensitive to suspect station data than squared error.
    robust = torch.sqrt(1.0 + norm.square()) - 1.0
    surface = (robust * valid).sum((0, 1, 2)) / valid.sum((0, 1, 2)).clamp_min(1)
    cont = (surface * f.new_tensor([3.0, 1.8, 0.85, 0.85, 1.0, 0.65, 1.5, 1.0, 0.5])).sum()
    # Predict dispersion separately so difficult cases cannot lower mean loss
    # simply by inflating their spread.
    residual = err[..., 0].detach().clamp(-45, 45)
    sigma = f[..., 9]
    nll = 0.5 * (residual / sigma).square() + sigma.log()
    dispersion = (nll * valid[..., 0]).sum() / valid[..., 0].sum().clamp_min(1)

    r = truth[..., 8]
    reports = torch.stack(
        (
            r,
            truth[..., 13],
            truth[..., 15],
            truth[..., 11],
            truth[..., 10],
            truth[..., 5],
            wet6,
        ),
        dim=-1,
    )
    target = torch.stack(
        (
            r >= 0.01,
            truth[..., 13] >= 0.5,
            truth[..., 15] >= 0.5,
            truth[..., 11] < 1,
            truth[..., 10] < 3,
            truth[..., 5] >= 30,
            wet6 > 0.5,
        ),
        dim=-1,
    ).float()
    probs = f[..., [10, 12, 13, 14, 15, 16, 17]]
    known = torch.isfinite(reports)
    bce = F.binary_cross_entropy(probs.clamp(1.0e-6, 1 - 1.0e-6), target, reduction="none")
    bce = (bce * known).sum((0, 1, 2)) / known.sum((0, 1, 2)).clamp_min(1)
    events = (bce * f.new_tensor([3.0, 2.0, 2.0, 1.0, 1.0, 0.8, 1.5])).sum()
    # Gamma deviance on wet observations estimates conditional mean, *not*
    # the median duration or a deterministic rain/no-rain decision.
    amount = f[..., 11]
    ratio = torch.where(r >= 0.01, r.nan_to_num().clamp(0.01, 4) / amount, 1.0)
    rain = (ratio - ratio.log() - 1).sum() / (r >= 0.01).sum().clamp_min(8)
    diff = (a - profile.nan_to_num()) / f.new_tensor(A_SCALE)
    measured = torch.isfinite(profile)
    upper = (
        (torch.sqrt(1 + diff.square()) - 1) * measured * f.new_tensor([1.5, 0.7, 0.9, 0.9, 1.5])
    ).sum() / measured.sum().clamp_min(1)
    return torch.stack((cont, 0.25 * dispersion, events, 0.18 * rain, 4 * upper))


def lead_sample(rng: np.random.Generator, n: int) -> np.ndarray:
    """Stratify leads so that short-range gradients are never starved."""
    edges = [0, 1, 2, 4, 6, 10, 15, 20, 25, 31, 37, 43, 49]
    if NATIONAL:
        edges.extend([55, 61])
    if HORIZON == 84:
        edges.extend(range(64, 86, 3))
    return rng.integers(edges[:-1], edges[1:], size=(n, len(edges) - 1))


@torch.inference_mode()
def validate(net: PlainsNet, history: History, hours: np.ndarray, q: np.ndarray) -> dict:
    """Fixed validation examples, untouched by the optimizer."""
    # Compare on the same device used by the hourly forecast process.
    if next(net.parameters()).device.type != "cpu":
        net = deepcopy(net).cpu()
    net.eval()
    losses, errors = [], []
    for ranks in np.array_split(hours, math.ceil(len(hours) / 12)):
        x = batch(history.inputs(ranks), VALID_LEADS)
        obs, upper = history.labels(ranks, x.leads.numpy(), q)
        f, ua = net(x, torch.from_numpy(q))
        wet6 = event6(history, ranks, x.leads.numpy(), q)
        loss = components(
            f,
            torch.from_numpy(obs),
            ua,
            torch.from_numpy(upper),
            torch.from_numpy(wet6),
            x.leads,
        )
        losses.append(loss.numpy())
        pred = f.numpy()
        errors.append(
            np.stack(
                [np.abs(pred[..., k] - obs[..., k]) for k in (0, 1, 4, 6)]
                + [
                    np.where(
                        np.isfinite(obs[..., 8]),
                        (pred[..., 10] - (obs[..., 8] >= 0.01).astype(float)) ** 2,
                        np.nan,
                    )
                ],
                axis=-1,
            )
        )
    score = np.mean(losses, axis=0)
    stats = np.nanmean(np.concatenate(errors), axis=(0, 2))
    return dict(
        loss=float(score.sum()),
        parts=score.round(4).tolist(),
        **{
            k: stats[:, i].round(5).tolist()
            for i, k in enumerate(("temp_mae", "dew_mae", "wind_mae", "pressure_mae", "brier"))
        },
    )


def parse_date(date: str) -> int:
    return hour(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC))


class TrainingBudget:
    """Yield CPU at forecast-hour boundaries and under host pressure."""

    def __init__(self) -> None:
        self.checked = time.monotonic()
        self.host = psutil.cpu_times()
        self.cpu = psutil.Process().cpu_times()
        self.process = psutil.Process()

    def yield_capacity(self) -> None:
        elapsed = time.monotonic() - self.checked
        if elapsed < 2:
            return
        if sys.platform == "darwin":
            thermal_backoff(elapsed)
        host, cpu = psutil.cpu_times(), self.process.cpu_times()
        owned = cpu.user + cpu.system - self.cpu.user - self.cpu.system
        busy = sum(
            getattr(host, k, 0) - getattr(self.host, k, 0) for k in ("user", "system", "nice", "softirq")
        )
        elsewhere = max(0.0, (busy - owned) / elapsed)
        available = max(0.45, (psutil.cpu_count() or 4) - 1.5 - elsewhere)
        extra = min(8.0, max(0.0, owned / available - elapsed))
        if extra:
            time.sleep(extra)
        reserve = 1500 * 2**20 if sys.platform == "darwin" else 5 * 2**30
        while psutil.virtual_memory().available < reserve:
            time.sleep(5)
        self.checked = time.monotonic()
        self.host, self.cpu = psutil.cpu_times(), self.process.cpu_times()


def train(
    folder: Path,
    start: int,
    split: int,
    end: int,
    steps: int,
    size: int,
    queries: int,
    check: int,
    validation: int,
    seed: int,
    rate: float,
    depth: int,
    dropout: float,
    resume: Path | None = None,
    upstream: bool = False,
    adaptive: bool = False,
    average: int = 0,
    evolve: bool = False,
    continue_run: bool = False,
    regional_source: Path | None = None,
    device: str | None = None,
) -> None:
    """Fit on [start,split), validate on [split,end). Keep the best checkpoint."""
    if split - start < 30 * 24 or end - split < 8 * 24:
        raise ValueError("Too little training or validation history")
    folder.mkdir(exist_ok=True, parents=True)
    if continue_run:
        if resume:
            raise ValueError("Use either a fresh fine-tune or a continuation")
        resume = folder / "latest.pt"
    if regional_source and resume:
        raise ValueError("Choose one initialization method")
    target = training_device(device)
    sites = catalog()["surface"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = target_ids(sites)
    prob = np.array([2.4 if sites[i]["asos"] else 1.0 for i in ids])
    prob /= prob.sum()
    LOG.info(
        "Opening %s to %s, verification from %s",
        instant(start),
        instant(end),
        instant(split),
    )
    series = History(start, training_surface(start, end - 1), upper_history(start, end - 1))
    tr = series.surface[: split - start]
    qualified = gauge_targets(tr, start)
    LOG.info("Gauge coverage gate %s on %d station hours", GAUGE_QC, qualified.sum())
    LOG.info(
        "Training observations %s, %.2f GiB, %d valid T",
        tr.shape,
        tr.nbytes / 2**30,
        sum(np.isfinite(chunk[..., 0]).sum() for chunk in np.array_split(tr, 25)),
    )
    if resume:
        net, previous = restore(resume)
        if previous.get("gauge_qc") != GAUGE_QC:
            raise ValueError("Checkpoint used a different gauge coverage rule")
        if previous["split"] > split:
            raise ValueError("Checkpoint contains later observations than training range")
    else:
        normals = temperature_normals(tr, start, coordinates(sites))
        net = build(
            normals,
            depth=depth,
            dropout=dropout,
            upstream=upstream,
            adaptive=adaptive,
            evolve=evolve,
        )
    transfer = previous.get("regional_source") if resume else None
    if regional_source:
        transfer = transfer_regional(net, regional_source, split, end)
        LOG.info("Starting from the shorter forecast at step %d", transfer["original_step"])
    if average < 0:
        raise ValueError("Averaging duration must be nonnegative")
    net.to(target)
    candidate = deepcopy(net).requires_grad_(False).eval() if average else net
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.025, betas=(0.9, 0.98))
    tail = HORIZON + 24
    starts = np.arange(start + 48, split - tail)
    coverage = np.isfinite(tr[48:-tail, :72, 0]).sum(-1)
    starts = starts[coverage >= 40]
    val_hours = rng.choice(np.arange(split, end - tail), validation, replace=False)
    val_q = rng.choice(target_ids(sites, in_state=True), min(72, len(ids)), replace=False)
    best = float("inf")
    ema = None
    offset = 0
    warm_start = False
    migrations = []
    if continue_run:
        required = {
            "start": start,
            "end": end,
            "split": split,
            "steps": steps,
            "size": size,
            "seed": seed,
            "queries": queries,
            "average": average,
            "rate": rate,
            "adaptive": adaptive,
            "upstream": upstream or adaptive,
            "evolve": evolve,
        }
        _, incumbent = restore(folder / "best.pt")
        if (
            any(m.get(k) != v for k, v in required.items() for m in (previous, incumbent))
            or net.depth != depth
            or net.dropout != dropout
            or len(val_hours) != previous.get("validation_size", len(val_hours))
            or incumbent.get("gauge_qc") != GAUGE_QC
        ):
            raise ValueError("Training recipe or previous best differs from the checkpoint")
        offset = int(previous["step"])
        best = float(incumbent["validation"]["loss"])
        migrations = list(previous.get("transfers", []))
        if not 0 < offset <= steps or incumbent["step"] > offset:
            raise ValueError("Inconsistent continuation step")
        checked = validate(candidate, series, val_hours, val_q)
        if not math.isclose(checked["loss"], previous["validation"]["loss"], rel_tol=0.0005):
            raise ValueError("Mapped observations or validation predictions changed during transfer")
        continuation = folder / "optimizer.pt"
        if continuation.exists():
            snapshot = torch.load(continuation, weights_only=True, map_location="cpu")
            if snapshot["step"] != offset or snapshot["trained"] != previous["trained"]:
                raise ValueError("Optimizer and network checkpoints differ")
            net.load_state_dict(snapshot["state"])
            opt.load_state_dict(snapshot["optimizer"])
            torch.set_rng_state(snapshot["torch"])
            if target.type == "mps" and snapshot.get("mps") is not None:
                torch.mps.set_rng_state(snapshot["mps"])
            rng.bit_generator.state = json.loads(snapshot["numpy"])
            ema = snapshot["ema"]
        else:
            # Older releases saved only the averaged weights. Preserve the validation
            # set and step schedule, warm the optimizer and avoid repeating batches.
            rng = np.random.default_rng([seed, offset, 719])
            torch.manual_seed(seed + offset)
            warm_start = True
            migrations.append({"step": offset, "optimizer": "reinitialized", "warmup": 160})
        LOG.info(
            "Verified step %d/%d loss %.6f best %.6f fresh optimizer %s",
            offset,
            steps,
            checked["loss"],
            best,
            warm_start,
        )
    if offset and previous.get("device", "cpu") != target.type:
        migrations.append({"step": offset, "from": previous.get("device", "cpu"), "to": target.type})
    began = time.monotonic()
    budget = TrainingBudget()
    for step in range(offset + 1, steps + 1):
        budget.yield_capacity()
        net.train()
        progress = step / steps
        lr = (
            rate
            * min(1.0, (step + 10) / min(500, steps * 0.1))
            * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * progress)))
        )
        if warm_start:
            lr *= min(1.0, (step - offset + 12) / 160)
        opt.param_groups[0]["lr"] = lr
        q = rng.choice(ids, queries, replace=False, p=prob)
        times = rng.choice(starts, size)
        leads = lead_sample(rng, size)
        x = batch(series.inputs(times), leads)
        obs, profile = series.labels(times, leads, q)
        wet6 = event6(series, times, leads, q)
        endpoint = times[:, None] + leads - start
        keep = qualified[endpoint[..., None], q]
        obs[..., 8][~keep] = np.nan
        # At a month boundary a six-hour event must have both months qualified.
        wet6[~keep | ~qualified[(endpoint - 5)[..., None], q]] = np.nan
        opt.zero_grad(set_to_none=True)
        if target.type != "cpu":
            x = type(x)(*(value.to(target) for value in x))
        surface, upper = net(x, torch.from_numpy(q).to(target))
        loss = components(
            surface,
            torch.from_numpy(obs).to(target),
            upper,
            torch.from_numpy(profile).to(target),
            torch.from_numpy(wet6).to(target),
            x.leads,
        )
        total = loss.sum()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if average and (step % 8 == 0 or step == steps or step % check == 0):
            # Warm up with a short horizon so early learning does not leave
            # the moving average anchored to its random initialization.
            weight = min(1.0, 8.0 / min(average, max(1.0, step / 10.0)))
            with torch.no_grad():
                for dest, src in zip(candidate.parameters(), net.parameters(), strict=True):
                    dest.lerp_(src, weight)
        ema = float(total.detach()) if ema is None else ema * 0.97 + 0.03 * float(total.detach())
        if step == offset + 1 or step % 100 == 0:
            LOG.info(
                "step %d/%d lr %.6f loss %.4f rate %.1f starts/s",
                step,
                steps,
                lr,
                ema,
                (step - offset) * size / (time.monotonic() - began),
            )
        if step % check == 0 or step == steps:
            result = validate(candidate, series, val_hours, val_q)
            meta = {
                "gauge_qc": GAUGE_QC,
                "horizon": HORIZON,
                "regional_source": transfer,
                "step": step,
                "seed": seed,
                "start": start,
                "split": split,
                "end": end,
                "validation": result,
                "validation_size": validation,
                "transfers": migrations,
                "device": target.type,
                "size": size,
                "queries": queries,
                "starts": len(starts),
                "average": average,
                "steps": steps,
                "rate": rate,
                "adaptive": net.adaptive,
                "upstream": net.upstream is not None,
                "evolve": net.evolution is not None,
                "trained": datetime.now(UTC).isoformat(),
            }
            with (folder / "scores.jsonl").open("a") as file:
                file.write(json.dumps(meta, allow_nan=False) + "\n")
            save(candidate, folder / "latest.pt", meta)
            if result["loss"] < best:
                best = result["loss"]
                save(candidate, folder / "best.pt", meta)
            # Training-only state stays out of the immutable public release.
            tmp = folder / "optimizer.partial"
            torch.save(
                {
                    "step": step,
                    "trained": meta["trained"],
                    "state": portable(net.state_dict()),
                    "optimizer": portable(opt.state_dict()),
                    "mps": torch.mps.get_rng_state() if target.type == "mps" else None,
                    "torch": torch.get_rng_state(),
                    "numpy": json.dumps(rng.bit_generator.state),
                    "ema": ema,
                },
                tmp,
            )
            tmp.replace(folder / "optimizer.pt")
            LOG.info(
                "validation %d loss %.5f T %s POP %s best %.5f",
                step,
                result["loss"],
                result["temp_mae"],
                result["brier"],
                best,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--start", type=parse_date, default="2005-01-01")
    ap.add_argument("--split", type=parse_date, default="2025-01-01")
    ap.add_argument("--end", type=parse_date, default="2026-01-01")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--queries", type=int, default=36)
    ap.add_argument("--check", type=int, default=2000)
    ap.add_argument("--validation", type=int, default=256)
    ap.add_argument("--seed", type=int, default=723)
    ap.add_argument("--rate", type=float, default=0.0011)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--device", choices=("cpu", "mps"))
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--regional-source", type=Path)
    ap.add_argument(
        "--continue-run",
        action="store_true",
        help="Continue this exact training recipe from latest.pt",
    )
    ap.add_argument("--upstream", action="store_true")
    ap.add_argument(
        "--adaptive",
        action="store_true",
        help="Learn displacements and local solar response",
    )
    ap.add_argument(
        "--evolve",
        action="store_true",
        help="Share regional dynamics between surface and upper forecasts",
    )
    ap.add_argument(
        "--average",
        type=int,
        default=0,
        help="Exponential weight averaging time in steps",
    )
    args = vars(ap.parse_args())
    train(ROOT / "training" / args.pop("name"), **args)
