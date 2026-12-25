"""Check mapped six-hour radar probabilities at all 43 leads, including hourly bounds."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .coverage import HORIZON
from .echo_strength import Strength
from .echo_window import PRODUCTS, EchoWindow, Windows
from .fusion import WIDTH, Fusion, Module
from .local_bias import Layout, locations
from .observations import instant
from .pack_sensors import FEATURES
from .reforecast import Replay
from .release import digest
from .train_echo_window import evaluate
from .training import TrainingBudget
from .window_data import history

LOG = logging.getLogger(__name__)


def launches(replay: Replay, starts: np.ndarray) -> np.ndarray:
    first = np.full((len(starts), len(replay.ids), 18), np.nan, np.float32)
    for begin, stop, block in replay.blocks():
        i = np.flatnonzero((starts >= begin) & (starts < stop))
        first[i] = block[starts[i] - begin, 0]
    if not np.isfinite(first).all():
        raise ValueError("Missing launch conditions for echo measurements")
    return first


def images(t: int, replay: Replay, keep: np.ndarray) -> dict:
    """Only reveal initial radar features from a scan pair available at the cutoff."""
    date = instant(t) - timedelta(seconds=1)
    for path in (FEATURES / "radar").glob(date.strftime("%Y%m%d_*.npz")):
        with np.load(path, allow_pickle=False) as src:
            if "starts" not in src:
                continue
            row = np.flatnonzero(src["starts"] == t)
            if not len(row):
                continue
            idx = replay.index[src["ids"]]
            if (idx < 0).any():
                raise ValueError("Unexpected radar site")
            x = np.full((3, len(replay.ids), WIDTH["radar"]), np.nan, np.float32)
            x[:, idx] = src["features"][row[0]]
            return {"radar": x[:, keep]}
    return {}


def components(folder: Path, development: bool) -> tuple[dict, Strength | None, dict]:
    # Match the rules for inclusion of the hourly products in a release.
    sensors, weights = {}, {}
    strength = None
    for name in ("echo", "radar"):
        path = folder / f"{name}.pt"
        if not path.is_file():
            continue
        module = Module.load(path, name)
        if not module.weights.any():
            continue
        if name == "echo" and not (development or module.info.get("eligible")):
            break
        if name == "radar" and "echo" not in sensors:
            break
        sensors[name] = module
        weights[path.name] = digest(path)
    path = folder / "strength.pt"
    if "echo" in sensors and path.is_file():
        candidate = Strength.load(path)
        if candidate.info["products"]:
            strength = candidate
            weights[path.name] = digest(path)
    return sensors, strength, weights


def verify(
    model: Path, sample: Path, source: Path, calibration: Path, folder: Path, development: bool = False
) -> dict:
    window = EchoWindow.load(model)
    replay = Replay(source, independent=not development)
    prior = window.info["selection"]
    keys = ("members", "inventory", "projection", "softness", "terrain", "calibration", "ids")
    if (not development and replay.start < prior["end"]) or any(prior[k] != replay.meta[k] for k in keys):
        raise ValueError("Selected weather inputs do not match the radar replay")
    if digest(calibration) != prior["calibration"]:
        raise ValueError("Different radar calibration")
    with np.load(sample, allow_pickle=False) as data:
        info = json.loads(str(data["source"]))
        if (
            not np.array_equal(replay.ids, data["ids"])
            or any(prior[k] != info[k] for k in keys[:5])
            or not np.array_equal(data["leads"], np.arange(1, HORIZON + 1))
        ):
            raise ValueError("All-hour radar forecast sample mismatch")
        predictors = data["pred"]
        starts = data["times"].astype(np.int64)
    if starts.min() < replay.start or starts.max() + HORIZON >= replay.end:
        raise ValueError("Six-hour radar sample falls outside evaluation period")
    cal = Calibration.load(calibration)
    obs = history(replay.start, replay.end)
    modules, strength, weights = components(folder, development)
    first = launches(replay, starts)
    layout = Layout.make(locations()[1])
    budget = TrainingBudget()
    units = []
    with_radar = 0
    leads = np.arange(1, HORIZON + 1)
    for j, t in enumerate(starts):
        budget.yield_capacity()
        valid = t + leads
        y = obs[valid - replay.start]
        keep = np.flatnonzero(np.isfinite(y[5:]).any(0))
        if not len(keep):
            continue
        raw = cal.apply(predictors[j : j + 1], leads, valid[None], layout)[0][:, keep]
        archive = images(int(t), replay, keep) if "radar" in modules else {}
        with_radar += int(bool(archive) and np.isfinite(archive["radar"]).any())
        fusion = Fusion(modules, int(t), archive)
        product = Windows(window)
        for h in range(HORIZON + 1):
            values = first[j, keep] if not h else raw[h - 1]
            _, echo, _ = fusion.apply(h, values)
            fields = {}
            if echo is not None:
                fields["echo_35dbz"] = 100 * echo[:, 1]
                if strength:
                    fields.update(strength.fields(int(t + h), h, values, echo))
            outputs = product.append(h, int(t), values, fields)
            if h < 6:
                continue
            valid_here = keep[np.isfinite(y[h - 1, keep])]
            if not len(valid_here):
                continue
            index = np.searchsorted(keep, valid_here)
            prediction = (
                np.stack(
                    [outputs.get(name, np.zeros(len(keep), np.float32))[index] for name in PRODUCTS], axis=1
                )
                / 100
            )
            units.append(
                (
                    prediction,
                    y[h - 1, valid_here],
                    valid_here,
                    np.full(len(index), t + h),
                    np.full(len(index), h),
                )
            )
        if j % 80 == 0:
            LOG.info("Six-hour verification %d/%d", j, len(starts))
    if not units:
        raise ValueError("No matched six-hour radar observations")
    p, truth, sites, valid, hours = (np.concatenate(col) for col in zip(*units, strict=True))
    if "echo_35dbz_6h" not in window.info["products"]:
        p[:, 0] = p[:, 1]
    report = evaluate(p, truth, sites, valid, hours, np.array(window.info["rates"]))
    groups = {name: {key: row[key] for key in window.info["products"]} for name, row in report.items()}
    return {
        "products": window.info["products"],
        "groups": groups,
        "weights": weights,
        "model": digest(model),
        "selection": development,
        "first": replay.start,
        "end": replay.end,
        "starts": len(starts),
        "radar_starts": with_radar,
        "leads": np.unique(hours).tolist(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "sample", "source", "calibration", "folder"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--development", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    options = vars(ap.parse_args())
    path = options.pop("out")
    path.write_text(json.dumps(verify(**options), indent=2, allow_nan=False))
