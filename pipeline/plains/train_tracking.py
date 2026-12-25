"""Fit small motion and intensity corrections on paired NEXRAD observations."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .accelerator import portable, training_device
from .archive import ROOT
from .motion import velocity
from .radar_history import HALF
from .tracking import CHANNELS, INTENSITY_WEIGHTS, REDUCE, VERSION, EchoState, Tracker
from .training import TrainingBudget
from .verify_motion import radar_cases, stamp

LOG = logging.getLogger(__name__)
WINDOWS = {"train": ("2020-04-01", "2025-01-01"), "selection": ("2025-01-01", "2026-01-01")}
CACHE = ROOT / "tracking_features" / ("v" + str(VERSION))
SIZE = 2 * HALF
TILE = SIZE // REDUCE
CROP = 48
TARGET = slice(HALF - CROP, HALF + CROP)
FORMAT = np.dtype(
    [
        ("x", "<f2", (TILE, TILE, CHANNELS)),
        ("base", "i1", (SIZE, SIZE)),
        ("positions", "<f2", (CROP * 2, CROP * 2, 2)),
        ("future", "i1", (CROP * 2, CROP * 2)),
        ("strong", "i4"),
        ("active", "i4"),
    ]
)


def cache_rows(path: Path, start: str, end: str) -> None:
    """Future scans are kept solely in the label array. Predictors stop at t=0."""
    budget = TrainingBudget()
    out = np.zeros(1, FORMAT)
    count = 0
    total = 0
    begin = time.monotonic()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for old, current, span, truth, inside in radar_cases(stamp(start), stamp(end)):
            total += 1
            budget.yield_capacity()
            # An upper bound on the intensity change. Cases below it have zero
            # gradient for the two target thresholds and no score contribution from hits.
            if np.max(current) < 14:
                continue
            flow = velocity(old, current, True, span, width=45, smoothing=11.0)
            scene = EchoState(old, current, flow, span)
            out["base"] = current
            out["strong"] = ((current >= 35) & inside).sum()
            out["active"] = ((current >= 20) & inside).sum()
            for h, actual in truth.items():
                x, pos = scene.features(h)
                out["x"] = x
                out["positions"] = pos[TARGET, TARGET]
                out["future"] = np.where(inside, actual, -128)[TARGET, TARGET]
                out.tofile(f)
                count += 1
            if total % 500 == 0:
                LOG.info(
                    "Packed %s from %d scan pairs, %d rows in %.0fs",
                    path.name,
                    total,
                    count,
                    time.monotonic() - begin,
                )
    if count < 10 or tmp.stat().st_size != count * FORMAT.itemsize:
        raise ValueError("Incomplete NEXRAD training data")
    tmp.replace(path)
    LOG.info(
        "Completed %s from %d pairs, %d rows in %.0fs", path.name, total, count, time.monotonic() - begin
    )


def cache(year: int, refresh: bool = False) -> np.ndarray:
    if not 2020 <= year <= 2024:
        raise ValueError("Year is outside NEXRAD fitting window")
    path = CACHE / f"{year}.dat"
    if refresh or not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        cache_rows(path, max(WINDOWS["train"][0], f"{year}-01-01"), f"{year + 1}-01-01")
    return np.memmap(path, mode="r", dtype=FORMAT)


def sample_echo(source: Tensor, positions: Tensor) -> Tensor:
    """Bilinear radar sampling with zero padding and gradients for the motion field.

    The Metal backend lacks grid_sample's backward pass. The four neighboring
    returns are observations, so only the fractional weights depend on motion.
    Positions are pixel centers in x, y order, as in EchoState.features.
    """
    n, _, rows, cols = source.shape
    padded = F.pad(source, (1, 1, 1, 1)).flatten(1)
    origin = positions.floor()
    dx, dy = (positions - origin).unbind(-1)
    left, top = (origin.long() + 1).unbind(-1)

    def corner(x: Tensor, y: Tensor) -> Tensor:
        index = y.clamp(0, rows + 1) * (cols + 2) + x.clamp(0, cols + 1)
        return padded.gather(1, index.reshape(n, -1)).view_as(dx)

    upper = torch.lerp(corner(left, top), corner(left + 1, top), dx)
    lower = torch.lerp(corner(left, top + 1), corner(left + 1, top + 1), dx)
    return torch.lerp(upper, lower, dy).unsqueeze(1)


def objective(net: Tracker, batch: np.ndarray) -> Tensor:
    """Train against later measured fractions and collocated returns.

    The sigmoid is a training-only approximation to a reflectivity cutoff. At
    verification time both hits and neighborhood scores use hard thresholds.
    """
    device = next(net.parameters()).device
    x = torch.from_numpy(batch["x"].astype("f")).to(device).permute(0, 3, 1, 2)
    src = torch.from_numpy(batch["base"].astype("f")).to(device).clamp_min(0).unsqueeze(1)
    truth = torch.from_numpy(batch["future"].astype("f")).to(device).unsqueeze(1)
    valid = (truth > -128).float()
    pos = torch.from_numpy(batch["positions"].astype("f")).to(device)
    update = net(x)
    delta = F.interpolate(update, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[
        :, :, TARGET, TARGET
    ]
    positions = pos + delta[:, :2].permute(0, 2, 3, 1)
    moved = sample_echo(src, positions)
    levels = truth.new_tensor([20, 35]).reshape(1, 2, 1, 1)
    observed = (truth >= levels).float()
    z = moved + delta[:, 2:]
    pred = torch.sigmoid((z - levels) / 1.8) * valid

    def fractions(a: Tensor) -> Tensor:
        return F.avg_pool2d(a, 11, 4)

    def loss(a: Tensor, b: Tensor) -> Tensor:
        dims = (0, 2, 3)
        # Aggregate over a batch so an isolated echo cannot dominate a dry scan.
        st = (a * b).sum(dims)
        denom = (a * a + b * b).sum(dims)
        return 1 - ((2 * st + 0.4) / (denom + 0.4)).mean()

    neighborhood = loss(fractions(pred), fractions(observed))
    cells = loss(pred, observed)
    smoothness = torch.diff(update, dim=2).square().mean() + torch.diff(update, dim=3).square().mean()
    return neighborhood + 0.42 * cells + 0.0008 * update.square().mean() + 0.002 * smoothness


def train(
    folder: Path, years: list[int], steps: int, size: int, seed: int, refresh: bool = False
) -> Tracker:
    import math
    from copy import deepcopy

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    budget = TrainingBudget()
    folder.mkdir(parents=True, exist_ok=True)
    samples = [cache(year, refresh) for year in years]
    active = np.concatenate([arr["active"] for arr in samples])
    strong = np.concatenate([arr["strong"] for arr in samples])
    # Mixed batches ensure that discrete convective cells get a learning signal
    # even though no or weak echoes dominate uniformly selected times.
    weights = 0.18 + np.minimum(1, active / 60) + np.minimum(1, strong / 20)
    indices = rng.choice(len(weights), size=(steps, size), replace=True, p=weights / weights.sum())
    split = np.cumsum([0] + [len(m) for m in samples])
    LOG.info("Train %d valid hours on %d years, steps %d, batch %d", len(weights), len(years), steps, size)
    net = Tracker().to(memory_format=torch.channels_last)
    target_device = training_device()
    net.to(target_device)
    shadow = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    losses = []
    t0 = time.monotonic()
    rows = np.empty(size, FORMAT)
    for i, idx in enumerate(indices, 1):
        budget.yield_capacity()
        for j, data in enumerate(samples):
            part = (idx >= split[j]) & (idx < split[j + 1])
            rows[part] = data[idx[part] - split[j]]
        opt.param_groups[0]["lr"] = (
            0.003 * min(1, (i + 12) / 90) * (0.10 + 0.45 * (1 + math.cos(i * math.pi / steps)))
        )
        opt.zero_grad(set_to_none=True)
        loss = objective(net, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        for before, now in zip(shadow.parameters(), net.parameters(), strict=True):
            before.lerp_(now.detach(), max(0.02, 3.0 / (2 + i)))
        losses.append(float(loss.detach()))
        if i % 100 == 0 or i in (1, 10, steps):
            LOG.info(
                "Tracking %d/%d, %.5f loss %.1f rows/s",
                i,
                steps,
                np.mean(losses),
                size * i / (time.monotonic() - t0),
            )
            losses = []
        if i % max(100, steps // 4) == 0 or i == steps:
            torch.save(
                {
                    "version": VERSION,
                    "width": shadow.width,
                    "model": portable(shadow.state_dict()),
                    "info": {
                        "years": years,
                        "steps": i,
                        "seed": seed,
                        "pairs": len(weights),
                        "windows": WINDOWS,
                        "intensity": INTENSITY_WEIGHTS,
                        "selected": [],
                    },
                },
                folder / f"step-{i}.pt",
            )
    return shadow.cpu()


def acceptable(row: dict) -> bool:
    """Require improvements at both 20 and 35 dBZ with a similar echo footprint."""
    if row["scans"] < 300 or row["matched_motion"] < 0.985:
        return False
    gains = []
    for t in ("20", "35"):
        a = row["movement"][t]
        b = row["motion_only"][t]
        if a["events"] < 2500 or a["csi"] < b["csi"] - 0.001:
            return False
        if abs(1 - a["forecast_frequency_ratio"]) > max(
            0.20, abs(1 - b["forecast_frequency_ratio"]) + 0.02
        ):
            return False
        gains.append(a["fss"] - b["fss"])
    return min(gains) >= 0 and sum(gains) >= 0.005


def select(folder: Path, steps: int) -> None:
    """Check true thresholded echoes in the following year before enabling any hour."""
    from .verify_motion import radar

    checkpoint = folder / f"step-{steps}.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["info"]["years"] != list(range(2020, 2025)):
        raise ValueError("Unexpected NEXRAD development window")
    start, end = WINDOWS["selection"]
    report = radar(stamp(start), stamp(end), checkpoint, selection=True)
    selected = []
    for h, scores in report["by_hour"].items():
        if acceptable(scores):
            selected.append(int(h))
        LOG.info("Echo F%s %s", h, scores)
    state["info"].update(selected=selected, development=report)
    torch.save(state, folder / "tracking.pt")
    (folder / "selection.json").write_text(json.dumps(state["info"], indent=2, allow_nan=False))
    LOG.info("Enabled neural NEXRAD corrections at hours %s", selected)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", default=2300, type=int)
    parser.add_argument("--size", default=12, type=int)
    parser.add_argument("--seed", default=3173, type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    years = list(range(2020, 2024 if args.pilot else 2025))
    if not args.select_only:
        train(args.output, years, args.steps, args.size, args.seed, args.refresh)
    if not args.pilot:
        select(args.output, args.steps)
