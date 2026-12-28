"""Reverse the entire advected texture, leaving the forecast weather intact."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_storm import archive, render
from scripts.fart_unified import (
    compare,
    draft,
    native_draw,
    protect,
    risk_maps,
    satellite,
    tendency,
    train,
    transfer,
    verification,
)

LOG = logging.getLogger(__name__)
METHODS = ("near", "rotated", "change")
SIGMA = 5.0
FLOOR = 0.4
WIDTH = 0.3


def density(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gaussian mean of a continuous echo threshold with coverage normalization."""
    if (
        z.ndim != 3
        or mask.shape != z.shape
        or mask.dtype != bool
        or not np.isfinite(z).all()
    ):
        raise ValueError("Incorrect support")
    result = np.zeros_like(z, dtype="f")
    for i, (a, m) in enumerate(zip(z, mask, strict=True)):
        if not (m & (a > 16.0)).any():
            continue
        source = render.smooth((a - 16.0) / 8.0) * m
        den = cv2.GaussianBlur(
            m.astype("f"), (0, 0), SIGMA, borderType=cv2.BORDER_CONSTANT
        )
        weight = cv2.GaussianBlur(
            source.astype("f"), (0, 0), SIGMA, borderType=cv2.BORDER_CONSTANT
        )
        result[i] = np.where(m, weight / np.maximum(0.01, den), 0)
    return np.clip(result, 0, 1)


def blend(
    base: np.ndarray,
    fixed: np.ndarray,
    reverse_base: np.ndarray,
    reverse_fixed: np.ndarray,
    mask: np.ndarray,
) -> dict:
    old = density(reverse_base, mask)
    new = density(reverse_fixed, mask)
    up = fixed > base

    def trust(z: np.ndarray) -> np.ndarray:
        return FLOOR + (1 - FLOOR) * render.smooth(z / WIDTH)

    fields = {}
    for k, near in [("near", new), ("rotated", new[:, ::-1, ::-1])]:
        score = np.where(up, near, 1 - near)
        if k == "rotated":
            score = np.where(mask[:, ::-1, ::-1], score, 0.0)
        fields[k] = protect.mix(base, fixed, trust(score))
    delta = np.where(up, new - old, old - new)
    fields["change"] = protect.mix(base, fixed, trust(delta))
    return fields


def policy(group: str) -> dict:
    return {
        "group": group,
        "control": compare.CONTROLS[group],
        "parent": risk_maps.PARENTS[group],
        "weather": draft.WEATHER[group],
        "multiplier": -1,
        "width": WIDTH,
        "sigma": SIGMA,
        "minimum": FLOOR,
        "source": digest(Path(__file__)),
        "drawing": digest(Path(native_draw.__file__)),
        "replay": digest(Path(replay.__file__)),
        "mix": digest(Path(protect.__file__)),
    }


def directory(root: Path, group: str) -> Path:
    return train.folder(root, transfer.PARENT) / group / "antithetic"


def run(root: Path, group: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = risk_maps.Parents(root, group)
    net = replay.Generator("mps")
    proof = native_draw.proof(root, net)
    plan = satellite.PLANS[group]
    ref = reader.parent.ref
    source = archive.complete(root, ref.info, plan, "weather", draft.WEATHER[group])
    out = directory(root, group)
    out.mkdir(exist_ok=True)
    spec = policy(group)
    method = freeze(out / "method.json", {**spec, "proof": proof})
    dests = {}
    files = {"inverted": {}}
    for k in METHODS:
        folder = out / k
        folder.mkdir(exist_ok=True)
        files[k] = {}
        dests[k] = (
            folder,
            freeze(folder / "method.json", {**spec, "name": k, "reference": method}),
        )
    start = time.monotonic()
    for j, t in enumerate(reader.issues, 1):
        if shutil.disk_usage(root).free < 25 * 2**30:
            raise RuntimeError("Research storage limit")
        pair, x = reader.get(t)
        dest = out / f"{t}.npz"
        if not dest.exists():
            path, _, _ = archive.check(
                root, ref.info, plan, t, "weather", source[str(t)]
            )
            with np.load(path, allow_pickle=False) as z:
                w = z["weather"].reshape(*pair.b.shape, 14)
                noise = z["noise"].reshape(pair.b.shape)
                mask = np.repeat(z["mask"], 3, axis=0)
            if not np.array_equal(mask, pair.mask):
                raise ValueError("Different weather mask")
            b, m = native_draw.draw(
                net, t, pair.h, w, -noise, mask, pair.p.astype("f"), x
            )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f, issue=t, method=method, site=pair.s, lead=pair.h, base=b, fixed=m
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != method
                or not np.array_equal(z["site"], pair.s)
                or not np.array_equal(z["lead"], pair.h)
            ):
                raise ValueError("Wrong antithetic forecast")
            other = blend(pair.b, pair.m, z["base"], z["fixed"], pair.mask)
        files["inverted"][str(t)] = digest(dest)
        for k, (folder, sig) in dests.items():
            files[k][str(t)] = tendency.store_file(
                folder / f"{t}.npz", t, sig, pair.s, pair.h, pair.mask, pair.b, other[k]
            )
        if j in (1, len(reader.issues)) or j % 4 == 0:
            LOG.info(
                "%s %d/%d %.1fs", group, j, len(reader.issues), time.monotonic() - start
            )
    maps = {}
    for k, (folder, sig) in dests.items():
        maps[k] = freeze(folder / "receipt.json", {"method": sig, "files": files[k]})
    LOG.info(
        "Inversion %s %s",
        group,
        freeze(
            out / "receipt.json",
            {"method": method, "files": files["inverted"], "maps": maps},
        ),
    )


def lock(root: Path, group: str, pin: str) -> tuple:
    home = directory(root, group)
    rec = archive.read(home / "receipt.json", pin)
    method = archive.read(home / "method.json", rec["method"])
    if any(method[k] != v for k, v in policy(group).items()) or set(rec["maps"]) != set(
        METHODS
    ):
        raise ValueError("Unregistered texture settings")
    return home, rec


def check(root: Path, group: str, pin: str, workers: int) -> None:
    home, rec = lock(root, group, pin)
    items = {}
    for k in METHODS:
        items[k] = verification.lock(
            root,
            group,
            home / k,
            rec["maps"][k],
            {**policy(group), "name": k, "reference": rec["method"]},
        )
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=tuple(compare.CONTROLS))
    parser.add_argument("--verify")
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    if a.verify:
        check(a.root, a.group, a.verify, a.workers)
    else:
        run(a.root, a.group)
