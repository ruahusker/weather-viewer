"""Choose upper-air weights on the development year and freeze them for later scoring."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .air import LEVELS, VERSION, WIDTH, AirNet, combine, inputs
from .archive import catalog
from .coverage import HORIZON
from .domain import pixel
from .interpolation import Analysis
from .products import rh
from .records import UPPER_STEPS, History, target_ids
from .train_air import END, SPLIT
from .training import TrainingBudget, site_signature
from .verification import station_pixels

LOG = logging.getLogger(__name__)
GROUPS = (slice(0, 2), slice(2, 5), slice(5, 8))
GROUP_NAMES = ("low", "middle", "high")
GAIN = np.array([0.26, 0.26, 0.11, 0.05, 0.08, 0.13, 0.13, 0.12], np.float32)


def statistics(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Separate errors in speed and vector, and in temperature, dew point and humidity."""
    t, d, u, v, z = np.moveaxis(a, -1, 0)
    t0, d0, u0, v0, z0 = np.moveaxis(y, -1, 0)
    errors = np.stack(
        (
            abs(t - t0),
            abs(d - d0),
            abs(rh(t, d) - rh(t0, d0)),
            abs(np.hypot(u, v) - np.hypot(u0, v0)),
            np.hypot(u - u0, v - v0),
            abs(z - z0),
        ),
        axis=-1,
    )
    return errors


def choose(err: np.ndarray, dates: np.ndarray, values: np.ndarray, importance: np.ndarray) -> float:
    """Use matched, multi-week blocks. Retain the base forecast on inconsistent gains."""
    losses = []
    for block in range(4):
        take = ((dates // (24 * 28)) % 4) == block
        means = np.nanmean(err[:, take], axis=tuple(range(1, err.ndim - 1)), dtype=np.float64)
        if np.any(~np.isfinite(means)) or np.any(means[0] <= 0):
            return 0.0
        losses.append(means / means[0])
    scores = np.array(losses) @ (importance / importance.sum())
    skill = 1 - scores.mean(0)
    regularized = skill - 0.0025 * values**2
    winner = int(regularized.argmax())
    if skill[winner] < 0.0015 or (scores[:, winner] < 1).sum() < 3:
        return 0.0
    return float(values[winner])


def tune(
    original: np.ndarray, extra: np.ndarray, actual: np.ndarray, dates: np.ndarray, leads: np.ndarray
) -> tuple:
    """Pool adjacent levels so small calibration samples do not create vertical jumps."""
    c = np.zeros((LEVELS, WIDTH), np.float32)
    values = np.arange(6, dtype=np.float32) * 0.2
    combined = np.stack([statistics(original + w * (extra - original), actual) for w in values])
    for name, group in zip(GROUP_NAMES, GROUPS, strict=True):
        err = combined[:, :, :, group]
        c[group, :2] = choose(err[..., :3], dates, values, np.array([2.0, 1.0, 1.0]))
        c[group, 2:4] = choose(err[..., 3:5], dates, values, np.array([1.0, 1.4]))
        c[group, 4] = choose(err[..., 5:], dates, values, np.array([1.0]))
        LOG.info("Layer %s network weights %s", name, c[group][0])
    blended = original + c * (extra - original)
    # Correct systematic temperature errors only with stable blocked improvements.
    # Both temperature and dew point enter the humidity calculation.
    offsets = np.zeros((LEVELS, 2), np.float32)
    block = (dates // (24 * 28)) % 4
    for group in GROUPS:
        for k in (0, 1):
            residual = actual[:, :, group, k] - blended[:, :, group, k]
            forecast = blended[:, :, group, :2]
            proposed = forecast.copy()
            for b in range(4):
                correction = np.nanmedian(residual[block != b], axis=(0, 1)).clip(-1.15, 1.15) * 0.65
                proposed[block == b, :, :, k] += correction
            trial = blended[:, :, group].copy()
            trial[..., :2] = proposed
            err = np.stack(
                [
                    combined_error[..., :3]
                    for combined_error in (
                        statistics(blended[:, :, group], actual[:, :, group]),
                        statistics(trial, actual[:, :, group]),
                    )
                ]
            )
            if choose(err, dates, np.array([0, 1]), np.array([2.0, 1.0, 1.0])):
                offsets[group, k] = np.nanmedian(residual, axis=(0, 1)).clip(-1.15, 1.15) * 0.65
    wind = np.linalg.norm(blended[..., 2:4], axis=-1)
    candidates = [0, 0.4, 0.7, 1.0]
    velocity = []
    for value in candidates:
        f = blended.copy()
        amp = value * GAIN * (0.83 + leads[:, None, None] / 138) * 24 / (24 + wind)
        f[..., 2:4] *= (1 + amp)[..., None]
        velocity.append(statistics(f, actual)[..., 3:5])
    costs = np.stack(velocity)
    gain = np.zeros(LEVELS, np.float32)
    for group in GROUPS:
        q = choose(costs[:, :, :, group], dates, np.array(candidates), np.array([1.0, 1.4]))
        gain[group] = q * GAIN[group]
    return c, gain, offsets


def remap(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.einsum("ij,bhjlc->bhilc", grid, values)


@torch.inference_mode()
def select(source: Path, models: list[Path], output: Path) -> dict:
    """Validate through the actual raster projection and against standard-level reports."""
    from .release import digest

    with np.load(source, allow_pickle=False) as data:
        origin = json.loads(str(data["source"]))
        times = data["times"]
        forecast = data["profile_forecast"]
    if (
        origin["start"] != SPLIT
        or origin["end"] != END
        or origin["inventory"] != site_signature()
        or times.min() < SPLIT + 48
        or times.max() >= END - (HORIZON + 24)
        or len(times) < 500
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Wrong profile selection interval")
    sites = catalog()["balloons"]
    ids = np.array([j for j, site in enumerate(sites) if pixel(site["lat"], site["lon"])])
    analysis = Analysis(target_ids(catalog()["surface"]), station_pixels(sites, ids))
    grid = analysis.aloft.toarray()
    members = []
    networks = []
    for m in models:
        item = torch.load(m, map_location="cpu", weights_only=True)
        conf = item["info"]
        if (
            conf["split"] > SPLIT
            or conf["end"] > END
            or conf["inventory"] != site_signature()
            or conf["version"] != VERSION
        ):
            raise ValueError("Incompatible balloon checkpoint")
        net = AirNet(
            conf["width"], conf["dropout"], conf.get("gradients", False), conf.get("steering", False)
        )
        net.load_state_dict(item["weights"])
        networks.append(net.eval())
        members.append(item)
    budget = TrainingBudget()
    archive = History.load(SPLIT, END - 1)
    predictions = []
    ages = []
    for batch in np.array_split(times, max(1, len(times) // 16)):
        budget.yield_capacity()
        window = archive.inputs(batch)
        ages.append(window.age)
        x = inputs(window, gradients=any(net.gradients for net in networks))
        predictions.append(np.mean([model(*x).numpy() for model in networks], axis=0))
    ages = np.concatenate(ages)
    result = np.concatenate(predictions)
    if result.shape != forecast.shape:
        raise ValueError("Profile anchor mismatch")
    leads = 12 * UPPER_STEPS[None, :] - ages[:, None]
    keep = (leads >= 1) & (leads <= HORIZON)
    valid = (times[:, None] + leads)[keep]
    observed = archive.upper[(valid - SPLIT) // 12][:, ids]
    baseline = remap(grid, forecast)[keep]
    predicted = remap(grid, result)[keep]
    coef, gains, offsets = tune(baseline, predicted, observed, valid, leads[keep])
    blend = combine(forecast, result, ages, coef, gains, offsets)
    final = remap(grid, blend)[keep]

    def score(a: np.ndarray) -> dict:
        err = statistics(a, observed)
        return {
            name: np.nanmean(err[:, :, group], axis=(0, 1, 2), dtype=np.float64).round(5).tolist()
            for name, group in zip(GROUP_NAMES, GROUPS, strict=True)
        }

    info = {
        "version": VERSION,
        "source": origin,
        "data": digest(source),
        "models": [m["info"] for m in members],
        "weights": coef.tolist(),
        "thermal": offsets.tolist(),
        "wind": gains.tolist(),
        "validation": {
            "core": score(baseline),
            "profile": score(predicted),
            "final": score(final),
            "starts": len(times),
            "measures": ["temp_c", "dew_c", "rh_pct", "speed_kt", "vector_kt", "height_m"],
        },
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False))
    torch.save({"members": members, "info": info}, output)
    LOG.info("Offsets %s, wind %s", offsets, gains)
    LOG.info("Profile development %s", info["validation"])
    return info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    torch.set_num_threads(1)
    select(**vars(parser.parse_args()))
