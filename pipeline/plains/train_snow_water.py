"""Learn snowpack density from co-measured depth and water, then test end to end."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .accelerator import training_device
from .domain import grid, terrain
from .release import digest
from .snow_water import SHAPES, SnowWater, features
from .training import TrainingBudget, parse_date
from .water_samples import DIRECTORY

LOG = logging.getLogger(__name__)
FIRST_TEST = parse_date("2026-01-01")
FIRST_SELECTION = parse_date("2025-01-01")


def points(rows: np.ndarray) -> np.ndarray:
    idx = (rows["y"], rows["x"])
    return np.column_stack([v[idx] for v in (*grid(), terrain())]).astype(np.float32)


def sample(year: int) -> np.ndarray:
    rows = np.load(DIRECTORY / f"pairs-{year}.npy", allow_pickle=False)
    if not np.all(
        (rows["valid"] >= parse_date(f"{year}-01-01"))
        & (rows["valid"] < parse_date(f"{year + 1}-01-01"))
    ):
        raise ValueError("Target outside water training year")
    # At small depths, rounding to the reported resolution dominates density.
    return rows[rows["depth"] >= 1]


def train(destination: Path, steps: int = 3200, seed: int = 64205) -> None:
    """Fit only 2020–24 observations. Select the lowest 2025 water MAE."""
    history = np.concatenate([sample(year) for year in range(2020, 2025)])
    dev = sample(2025)
    if not len(history) or not len(dev) or history["valid"].max() >= FIRST_SELECTION:
        raise ValueError("Ineligible training archive")
    baseline = float(np.median(history["water"] / history["depth"]))
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def tensors(rows: np.ndarray) -> tuple[torch.Tensor, ...]:
        x = features(rows["valid"], rows["depth"], points(rows))
        return tuple(
            torch.from_numpy(a.copy()).to(device)
            for a in (x, rows["depth"], rows["water"])
        )

    x, z, y = tensors(history)
    dx, dz, dy = tensors(dev)
    weights = []
    for i, shape in enumerate(SHAPES):
        tensor = torch.randn(shape) * 0.24 if i in (0, 2) else torch.zeros(shape)
        if i == 3:
            tensor.fill_(float(np.log(baseline / (1 - baseline))))
        weights.append(tensor.to(device).requires_grad_(True))
    a, b, c, d = weights

    def density(batch: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(torch.tanh(batch @ a + b) @ c + d)

    opt = torch.optim.AdamW(weights, lr=0.004, weight_decay=0.02)
    budget = TrainingBudget()
    best = np.inf
    chosen = None
    for step in range(1, steps + 1):
        if step % 32 == 1:
            budget.yield_capacity()
        indices = torch.from_numpy(rng.integers(len(history), size=1536)).to(device)
        pred = density(x[indices]) * z[indices]
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.smooth_l1_loss(pred, y[indices], beta=0.05)
        loss.backward()
        opt.step()
        if step == 1 or step % 80 == 0 or step == steps:
            with torch.no_grad():
                mae = float((density(dx) * dz - dy).abs().mean().cpu())
                if mae < best:
                    best, chosen = mae, step
                    model = SnowWater(
                        tuple(v.detach().cpu().numpy().copy() for v in weights),
                        int(dev["valid"].max()),
                        baseline,
                    )
            if step % 400 == 0:
                LOG.info("Step %d/%d dev %.5f best %.5f", step, steps, mae, best)
    if chosen is None:
        raise ValueError("No valid density estimate")
    constant = float(np.mean(abs(dev["water"] - dev["depth"] * baseline)))
    if not best < constant:
        raise ValueError(
            "No benefit over constant historical density on development data"
        )
    model.save(destination)
    summary = {
        "fitted": len(history),
        "selection": len(dev),
        "steps": steps,
        "selected": chosen,
        "cutoff": model.cutoff,
        "mae": best,
        "constant": constant,
        "baseline": baseline,
        "model": digest(destination),
        "device": str(device),
        "seed": seed,
        "sources": [
            digest(DIRECTORY / f"pairs-{year}.npy") for year in range(2020, 2026)
        ],
    }
    destination.with_suffix(".selection.json").write_text(
        json.dumps(summary, allow_nan=False)
    )
    LOG.info(
        "Snow water model trained on %d, selected on %d, dev %.5f vs %.5f inches",
        len(history),
        len(dev),
        best,
        constant,
    )


def scores(
    rows: np.ndarray, depth: np.ndarray, prediction: np.ndarray, baseline: float
) -> dict:
    """Compare learned and fixed ratios on identical forecasts and measurements."""
    result = {}
    target = rows["water"]
    if not len(target):
        raise ValueError("No water targets")
    for name, estimate in (
        ("model", prediction),
        ("fixed", depth * 0.10),
        ("historical", depth * baseline),
    ):
        difference = estimate.astype(np.float64) - target
        result[name] = {
            "mae": float(np.mean(np.abs(difference))),
            "bias": float(difference.mean()),
            "rmse": float(np.sqrt(np.mean(difference**2))),
        }
    result.update(
        n=len(rows),
        stations=len(np.unique(rows["id"])),
        snowy=int((rows["depth"] >= 1).sum()),
    )
    return result


def verify(path: Path, replay: Path) -> None:
    """Use untouched 2026 reports for the complete forecast and density-only checks."""
    model = SnowWater.load(path)
    selection = json.loads(path.with_suffix(".selection.json").read_text())
    meta = json.loads(replay.with_suffix(".json").read_text())
    if (
        meta["start"] < FIRST_TEST
        or model.cutoff >= FIRST_TEST
        or meta["replay"] != digest(replay)
        or selection["model"] != digest(path)
        or selection["cutoff"] != model.cutoff
    ):
        raise ValueError("Water verification inputs have changed")
    obs = sample(2026)
    predicted = model.predict(obs["valid"], obs["depth"], points(obs))
    summary = {
        "selection": selection,
        "replay": meta,
        "measured_depth": scores(obs, obs["depth"], predicted, model.baseline),
    }
    rows = np.load(replay, allow_pickle=False)
    if (
        len(rows) != meta["reports"]
        or not np.all(rows["valid"] - rows["lead"] >= meta["start"])
        or rows["valid"].max() >= meta["end"]
    ):
        raise ValueError("Invalid water replay hours")
    coords = points(rows)
    for mode in ("sparse", "full"):
        pred = model.predict(rows["valid"], rows[mode], coords)
        result = {}
        for name, keep in (
            ("all", slice(None)),
            ("snow", rows["depth"] >= 1),
            ("early", rows["lead"] <= 12),
            ("middle", (rows["lead"] > 12) & (rows["lead"] <= 36)),
            ("late", rows["lead"] > 36),
        ):
            result[name] = scores(
                rows[keep], rows[mode][keep], pred[keep], model.baseline
            )
        summary[mode] = result
        LOG.info("%s %s", mode, result["all"])
    path.with_suffix(".test.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    if args.test:
        verify(args.model, args.test)
    else:
        train(args.model)
