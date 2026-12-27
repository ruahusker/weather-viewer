"""Draw private 3 km maps with matched noise and one immutable configuration."""

from __future__ import annotations

import argparse
import logging
import re
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_storm import (
    archive,
    cases,
    parity,
    predict,
    reference,
    render,
    weather,
)

LOG = logging.getLogger(__name__)


def safe(key: str) -> str:
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", key):
        raise ValueError("Invalid key")
    return key


def folder(root: Path, group: str, name: str) -> Path:
    if group not in ("fit", "reserve", "audit"):
        raise ValueError("Wrong forecast cohort")
    return root / "storm" / group / "products" / safe(name)


def settings(root: Path, group: str, name: str, pin: str) -> tuple:
    spec = archive.read(root / "storm/designs" / (safe(name) + ".json"), pin)
    if (
        spec["group"] != group
        or spec["name"] != name
        or spec["r29a"] != cases.REF
        or not spec["arms"]
        or "r29a" in spec["arms"]
    ):
        raise ValueError("Experiment identity")
    result = {}
    for key, v in spec["arms"].items():
        recipe = render.Recipe(**v["recipe"])
        recipe.validate()
        if v["input"] not in predict.ARMS:
            raise ValueError("Unknown probability source")
        result[safe(key)] = (predict.ARMS.index(v["input"]), recipe)
    if group != "fit" and (
        set(result) != set(predict.ARMS)
        or any(result[k][0] != j for j, k in enumerate(predict.ARMS))
        or len({r for i, r in result.values()}) != 1
    ):
        raise ValueError("Reserve one decision arm and two controls")
    return spec, result


def risks(root: Path, spec: dict, info: dict) -> tuple:
    g = spec["group"]
    location = predict.destination(root, g, spec["tag"], spec["epochs"])
    receipt = archive.read(location / "receipt.json", spec["predictions"])
    cfg = archive.read(location / "method.json", receipt["method"])
    if (
        cfg["code"] != digest(Path(predict.__file__))
        or cfg["plan"] != spec["plan"]
        or cfg["tag"] != spec["tag"]
        or cfg["group"] != g
        or cfg["epochs"] != spec["epochs"]
        or cfg["arms"] != list(predict.ARMS)
        or cfg["r29a"] != cases.REF
        or cfg["predictions"] != list(predict.network.NAMES)
        or not set(cfg["forecasts"]) <= set(cases.launches(info))
        or sorted(cfg["forecasts"]) != sorted(map(int, receipt["files"]))
    ):
        raise ValueError("Incompatible risk maps")
    if g != "fit" and set(cfg["forecasts"]) != set(cases.launches(info)):
        raise ValueError("Full verification roster required")
    return location, receipt, cfg


def load_day(
    root: Path, info: dict, spec: dict, t: int, pred: tuple, control: tuple
) -> tuple:
    loc, manifest, _ = pred
    src = loc / f"{t}.npz"
    row = archive.read(loc / f"{t}.json", manifest["files"][str(t)])
    if (
        row["method"] != manifest["method"]
        or row["issue"] != t
        or row["file"] != digest(src)
    ):
        raise ValueError("Changed probabilities")
    saved, r, wx = control
    ref = saved / src.name
    if digest(ref) != r["files"][str(t)] or row["inputs"]["weather"] != wx[str(t)]:
        raise ValueError("Weather mismatch")
    path, _, method = archive.check(root, info, spec["plan"], t, "weather", wx[str(t)])
    with np.load(src) as z, np.load(ref) as b, np.load(path) as w:
        archive.aligned(z, info, t, manifest["method"])
        archive.aligned(b, info, t, r["method"])
        archive.aligned(w, info, t, method)
        if str(b["weather"]) != wx[str(t)]:
            raise ValueError("Wrong baseline")
        return z["p"], (
            w["at"],
            t,
            w["lead"],
            w["weather"],
            w["noise"],
            w["mask"],
            b["base"],
        )


def protect(
    maps: np.ndarray, base: np.ndarray, mask: np.ndarray, h: np.ndarray
) -> None:
    """Check all forecast cells including those unavailable in the scoring archive."""
    if (
        maps.shape != base.shape
        or maps.dtype != np.float32
        or not np.isfinite(maps).all()
    ):
        raise ValueError("Incomplete map")
    ok = (
        mask[:, None]
        & ((h[:, None, None, None] + np.arange(3)[None, :, None, None]) > 15)
        & (base < 35)
    )
    if not np.array_equal(maps >= 35, base >= 35) or not np.array_equal(
        maps[~ok], base[~ok]
    ):
        raise ValueError("Protected area changed")


def run(root: Path, group: str, name: str, pin: str) -> None:
    spec, configs = settings(root, group, name, pin)
    info = cases.load(root, group, spec["plan"])
    pred = risks(root, spec, info)
    control = parity.read_control(root, info, spec["plan"], spec["control"])
    net = replay.Generator("mps")
    directory = folder(root, group, name)
    directory.mkdir(exist_ok=True, parents=True)
    names = list(configs)
    work = pred[2]["forecasts"]
    method = freeze(
        directory / "method.json",
        {
            "plan": spec["plan"],
            "design": pin,
            "name": name,
            "code": digest(Path(__file__)),
            "renderer": digest(Path(render.__file__)),
            "weights": reference.PINS[reference.SHARP],
            "release": cases.REF,
            "generator": weather.GEN,
            "forecasts": work,
            "arms": names,
            "recipes": {k: asdict(r) for k, (_, r) in configs.items()},
        },
    )
    files = {}
    start = time.monotonic()
    for j, t in enumerate(work, 1):
        data, inputs = load_day(root, info, spec, t, pred, control)
        dest = directory / f"{t}.npz"
        sites, h, at = archive.order(info, t)
        if not dest.exists():
            output = []
            changed = []
            for k, r in configs.values():
                maps, changes = render.sample(net, r, data[:, :, k], *inputs)
                protect(maps, inputs[-1], inputs[-2], h)
                output.append(maps)
                changed.append(changes)
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    issue=t,
                    site=sites,
                    lead=h,
                    at=at,
                    method=method,
                    maps=np.stack(output, axis=2),
                    changes=np.stack(changed, axis=2),
                )
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            archive.aligned(z, info, t, method)
            stored = z["maps"]
            if stored.shape != (len(h), 3, len(names), 128, 128):
                raise ValueError("Changed configuration")
            for k in range(len(names)):
                protect(stored[:, :, k], inputs[-1], inputs[-2], h)
        files[str(t)] = digest(dest)
        LOG.info(
            "%d/%d launch %d elapsed %.1fs", j, len(work), t, time.monotonic() - start
        )
    LOG.info(
        "Products %s",
        freeze(
            directory / "receipt.json",
            {"plan": spec["plan"], "method": method, "files": files},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "reserve", "audit"))
    p.add_argument("name")
    p.add_argument("--design", required=True)
    a = p.parse_args()
    run(a.root, a.group, a.name, a.design)
