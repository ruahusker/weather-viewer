"""Join M1 native trajectories and M5 launch weather strictly by site and clock.

Only the training commands open a radar label on 2024–25. Forecasters use
prepare_inputs and can work without any measurement folders installed.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, signals, targets, weather

LOG = logging.getLogger(__name__)
TRAIN = ("fit", "extra")


def prepare_inputs(
    root: Path,
    info: dict,
    pin: str,
    t: int,
    wx: str | None = None,
    phys: str | None = None,
) -> tuple:
    """No observations from verification or forecasts at later launch times."""
    f, a, _ = archive.check(root, info, pin, t, "weather", wx)
    p, b, _ = archive.check(root, info, pin, t, "physics", phys)
    with np.load(p, allow_pickle=False) as u, np.load(f, allow_pickle=False) as w:
        at = u["at"]
        leads = u["lead"]
        origin = u["offset"] + 2 * signals.OFFSET
        if str(u["source"]) != str(w["source"]) or not np.array_equal(
            origin, at - 64 + 1 - at % 2
        ):
            raise ValueError("Unmatched source or physical grid offset")
        mask = u["mask"]
        history = u["x"]
        states = w["states"]
        domain = w["mask"]
    inputs = np.empty((len(at), 3, 64, 64, signals.WIDTH), "f2")
    flow = np.empty((len(at), 3, 64, 64, 2), "f")
    for j, (coord, h) in enumerate(zip(at, leads, strict=True)):
        loc = tuple(map(int, coord))
        aligned = domain[j][weather.lattice(loc)]
        if not np.array_equal(aligned, mask[j][signals.REGION]) or not np.array_equal(
            np.isfinite(states[j, ..., 0]),
            np.broadcast_to(aligned, states[j, ..., 0].shape),
        ):
            raise ValueError("Displaced weather support")
        inputs[j], flow[j] = signals.features(
            states[j], history[j], mask[j], loc, t, int(h)
        )
    return inputs, flow, {"weather": a, "physics": b}


def training_only(group: str) -> None:
    if group not in TRAIN or cases.FAMILIES[group] > 2025:
        raise ValueError("Fitting is limited to 2024 and 2025")


def observations(root: Path, info: dict, pin: str, t: int, labels: str) -> np.ndarray:
    group = info["group"]
    training_only(group)
    path = root / "storm" / group / "labels"
    index = archive.read(path / "receipt.json", labels)
    meta = archive.read(path / "method.json", index["method"])
    f = path / f"{t}.npz"
    if (
        meta["plan"] != pin
        or meta["forecast"] is not None
        or digest(f) != index["files"][str(t)]
        or set(map(int, index["files"])) != set(cases.launches(info))
    ):
        raise ValueError("Invalid training labels")
    with np.load(f, allow_pickle=False) as z:
        archive.aligned(z, info, t, index["method"])
        return z["y"]


def save(path: Path, x: np.ndarray) -> str:
    if not path.exists():
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.save(f, x, allow_pickle=False)
        tmp.replace(path)
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.dtype != x.dtype or not np.array_equal(arr, x):
        raise ValueError("Different arrays on disk")
    return digest(path)


def record(root: Path, info: dict, pin: str, t: int, labels: str, method: str) -> str:
    group = info["group"]
    training_only(group)
    folder = root / "storm" / group / "examples"
    doc = folder / f"{t}.json"
    xp = folder / f"{t}.x.npy"
    yp = folder / f"{t}.y.npy"
    if doc.exists():
        a = archive.read(doc)
        if (
            a["method"] != method
            or a["issue"] != t
            or digest(xp) != a["x"]
            or digest(yp) != a["y"]
        ):
            raise ValueError("Changed examples")
        return digest(doc)
    if shutil.disk_usage(root).free < 16 * 1024**3:
        raise OSError("Need additional scratch space")
    x, v, sources = prepare_inputs(root, info, pin, t)
    obs = observations(root, info, pin, t, labels)
    sites, leads, at = archive.order(info, t)
    y = np.stack(
        [
            targets.make(radar, flow, tuple(map(int, center)))
            for radar, flow, center in zip(obs, v, at, strict=True)
        ]
    )
    count = np.isfinite(obs).any(axis=(2, 3))
    if not np.array_equal(count, (y[..., 0] > 0).any(axis=(2, 3))):
        raise ValueError("Missing coverage changed")
    # Every radar observation within 144 km is interior. The overlap weights
    # of the four 3 km quadrants must sum exactly to its measured area.
    for j, coverage in enumerate((np.isfinite(obs), obs >= 5, obs >= 20, obs >= 35)):
        if not np.array_equal(
            coverage.sum(axis=(2, 3)), 4 * y[..., j].sum(axis=(2, 3))
        ):
            raise ValueError("Observed area was lost")
    return freeze(
        doc,
        {
            "method": method,
            "issue": t,
            "source": sources,
            "x": save(xp, x),
            "y": save(yp, y),
            "frames": int(count.sum()),
            "covered": int(np.isfinite(obs).sum()),
            "wet": int((obs >= 20).sum()),
            "lead": leads.tolist(),
            "site": sites.tolist(),
        },
    )


def schema(root: Path, info: dict, pin: str, labels: str) -> str:
    group = info["group"]
    training_only(group)
    folder = root / "storm" / group / "examples"
    folder.mkdir(exist_ok=True)
    return freeze(
        folder / "method.json",
        {
            "plan": pin,
            "labels": labels,
            "signals": digest(Path(signals.__file__)),
            "code": digest(Path(__file__)),
            "targets": digest(Path(targets.__file__)),
            "x_columns": signals.WIDTH,
            "y_columns": targets.NAMES,
            "group": group,
        },
    )


def verify(
    root: Path, info: dict, pin: str, labels: str, weather_pin: str, physics_pin: str
) -> str:
    group = info["group"]
    training_only(group)
    method = schema(root, info, pin, labels)
    source = {
        n: archive.complete(root, info, pin, n, checksum)
        for n, checksum in (("weather", weather_pin), ("physics", physics_pin))
    }
    folder = root / "storm" / group / "examples"
    files = {}
    for t in cases.launches(info):
        mark = folder / f"{t}.json"
        data = archive.read(mark)
        if data["source"] != {k: v[str(t)] for k, v in source.items()}:
            raise ValueError("Modified source for training")
        files[str(t)] = record(root, info, pin, t, labels, method)
    return freeze(
        folder / "receipt.json",
        {
            "method": method,
            "plan": pin,
            "group": group,
            "files": files,
            "weather": weather_pin,
            "physics": physics_pin,
            "labels": labels,
        },
    )


def run(a: argparse.Namespace) -> None:
    info = cases.load(a.root, a.group, a.plan)
    method = schema(a.root, info, a.plan, a.labels)
    if a.seal:
        if not a.weather or not a.physics:
            raise ValueError("Missing input receipts")
        LOG.info(
            "Sealed %s", verify(a.root, info, a.plan, a.labels, a.weather, a.physics)
        )
        return
    if not a.issues:
        raise ValueError("Specify completed issues")
    for t in a.issues:
        LOG.info(
            "%s %d %s", a.group, t, record(a.root, info, a.plan, t, a.labels, method)
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=TRAIN)
    p.add_argument("--plan", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--issues", nargs="+", type=int)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--weather")
    p.add_argument("--physics")
    run(p.parse_args())
