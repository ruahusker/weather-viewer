"""Recheck frozen Pacific buoy forecasts on a CPU using only the station archive.

This is a separate research entry point. It cannot publish a forecast or approve
weights. Group errors by *valid* week to keep repeated forecasts of the same
observation together. Week counts are descriptive, not independent storm counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import marine_forecast as marine

LOG = logging.getLogger(__name__)
METHODS = ("persist", "trend", "marine")


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _epoch(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp()) // 3600


def _load(archive: Path, model: Path) -> tuple[np.ndarray, int, list[marine.MarineForecaster]]:
    history = json.loads((archive / "manifest.json").read_bytes())
    config = json.loads((model / "selection.json").read_bytes())
    path = archive / "stations.npy"
    sites = history["stations"]
    if (
        not (_digest(path) == history["prepared"] == config["prepared"])
        or config["train"] != [2014, 2023]
        or config["dev"] != 2024
        or config["source"] != _digest(Path(marine.__file__))
        or list(sites.items()) != list(config["stations"].items())
        or tuple(history["fields"]) != marine.INPUTS
        or history["first"] != _epoch(2014)
        or not _epoch(2026) <= history["through"] < _epoch(2027) - 9 * 24
        or set(config["members"]) != {"303", "498"}
    ):
        raise ValueError("Mismatched pressure study inputs or holdout dates")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != (history["through"] - history["first"] + 1, len(sites), len(marine.INPUTS)):
        raise ValueError("Wrong number of hourly measurements, stations or fields")
    members = []
    for seed, record in config["members"].items():
        member_path = model / f"member-{seed}.pt"
        if _digest(member_path) != record["sha"]:
            raise ValueError(f"Unexpected marine checkpoint for {seed}")
        net = marine.MarineForecaster(np.array(list(sites.values()), dtype="f"))
        state = torch.load(member_path, map_location="cpu", weights_only=True)
        for name, value in net.named_buffers():
            if not torch.allclose(value, state[name], atol=1e-6, rtol=1e-5):
                raise ValueError("Weight file and station geometry disagree")
        net.load_state_dict(state, strict=True)
        members.append(net.eval())
    return data, history["first"], members


def _predict(
    history: np.ndarray, issue: np.ndarray, members: list[marine.MarineForecaster]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, last = marine.history_features(history, issue)
    rate = np.nan_to_num((last - history[:, -4, :, :3]) / 3).clip(-3, 3)
    # Closed bins stop at issue minus one hour. Even F00 is a one-hour step.
    elapsed = np.arange(1, marine.LEADS + 1, dtype="f")[None, :, None, None]
    persist = np.broadcast_to(last[:, None], (len(issue), marine.LEADS, *last.shape[1:]))
    trend = persist + (3 * (1 - np.exp(-elapsed / 3))) * rate[:, None]
    with torch.inference_mode():
        x = torch.from_numpy(features)
        forecast = torch.stack([net(x) for net in members]).mean(0)
    return persist, trend, marine.restore(forecast.numpy(), last)


def _errors(truth: np.ndarray, predictions: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Sum absolute pressure and wind vector errors over common sites per issue and lead."""
    if any(q.shape != truth.shape for q in predictions) or len(predictions) != len(METHODS):
        raise ValueError("Unpaired buoy checks")
    errors = np.stack(predictions, axis=-1).astype("d") - truth[..., None]
    scores = np.stack(
        (np.abs(errors[..., 0, :]), np.hypot(errors[..., 1, :], errors[..., 2, :])), axis=-2
    )
    common = np.isfinite(scores).all(axis=-1)
    return common.sum(axis=2), np.where(common[..., None], scores, 0).sum(axis=2)


def _summarize(valid: np.ndarray, counts: np.ndarray, totals: np.ndarray) -> dict:
    """Summarize pooled skill and the number of seven-day periods improved."""
    if valid.shape != counts.shape or totals.shape != (*counts.shape, len(METHODS)):
        raise ValueError("Misaligned scores")
    if not counts.sum():
        return {"count": 0}
    weeks = valid.ravel() // (7 * 24)
    weekly_count = np.bincount(weeks, weights=counts.ravel())
    weekly = np.column_stack(
        [np.bincount(weeks, weights=s.ravel()) for s in np.moveaxis(totals, -1, 0)]
    )
    keep = weekly_count > 0
    means = weekly[keep].sum(axis=0) / weekly_count.sum()
    return {
        "count": int(weekly_count.sum()),
        "mae": dict(zip(METHODS, means.tolist(), strict=True)),
        "weeks_with_data": int(keep.sum()),
        "weeks_beating_both": int(np.sum(weekly[keep, 2] < weekly[keep, :2].min(axis=1))),
    }


def _evaluate(
    year: int, data: np.ndarray, first: int, members: list[marine.MarineForecaster]
) -> dict:
    lo, hi = _epoch(year), min(_epoch(year + 1), first + len(data))
    starts = np.arange(lo, hi - marine.LEADS + 1)
    hours = np.arange(marine.LEADS)
    if not len(starts) or starts[0] - first < marine.HISTORY:
        raise ValueError("Insufficient hours for verification")
    counts = np.empty((len(starts), marine.LEADS, 2), dtype=np.int64)
    sums = np.empty((*counts.shape, len(METHODS)), dtype=np.float64)
    for pos in range(0, len(starts), 256):
        block = slice(pos, pos + 256)
        idx = starts[block, None] - first
        previous = data[idx - np.arange(marine.HISTORY, 0, -1)]
        forecasts = _predict(previous, starts[block], members)
        counts[block], sums[block] = _errors(data[idx + hours, :, :3], forecasts)

    valid = starts[:, None] - lo + hours
    result = {"issues": len(starts)}
    for i, key in enumerate(("pressure_hpa", "wind_vector_ms")):
        result[key] = {
            name: _summarize(valid[:, sl], counts[:, sl, i], sums[:, sl, i])
            for name, sl in [
                ("F01-18", slice(1, None)),
                *((f"F{h:02d}", slice(h, h + 1)) for h in hours),
            ]
        }
    return result


def verify(archive: Path, model: Path) -> dict:
    """Independently re-evaluate the fixed 2025 and 2026 test windows."""
    data, first, members = _load(archive, model)
    return {
        "approved": False,
        "selection": _digest(model / "selection.json"),
        "prepared": _digest(archive / "stations.npy"),
        "verifier": _digest(Path(__file__)),
        "years": {str(y): _evaluate(y, data, first, members) for y in (2025, 2026)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    result = verify(args.archive, args.model)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    LOG.info("Wrote Pacific buoy verification to %s", args.output)


if __name__ == "__main__":
    main()
