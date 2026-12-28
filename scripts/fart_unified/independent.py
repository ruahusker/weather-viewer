"""Test ordinary drawing variability at fixed weather and the original steering.

Use four prior replay seeds without refitting. Require identical decisions at
20 dBZ for every r29a map. Save the paired matched masks before any scoring.
"""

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
from scripts.fart_storm import archive, cases, textures, weather
from scripts.fart_unified import (
    arrays,
    draft,
    native_draw,
    risk_maps,
    satellite,
    texture_score,
    transfer,
)

LOG = logging.getLogger(__name__)
HISTORIC = "7fec6d30d3a9d7bbed8cab61fa87c685d2c8365e1e3cb3ed609528b7f64918de"
GROUP = "fit"


def origin(root: Path) -> Path:
    return root / "unified" / "models" / transfer.PARENT / GROUP / "independent"


def policy() -> dict:
    return {
        "code": digest(Path(__file__)),
        "prior": HISTORIC,
        "parent": risk_maps.PARENTS[GROUP],
        "weather": draft.WEATHER[GROUP],
        "plan": satellite.PLANS[GROUP],
        "seeds": list(textures.REPEATS),
        "method": digest(Path(textures.__file__)),
        "generator": digest(Path(native_draw.__file__)),
        "compare": digest(Path(texture_score.__file__)),
        "level": 20,
        "velocity": "control",
    }


def historical(root: Path, info: dict, t: int, ref: dict) -> np.ndarray:
    path = textures.folder(root) / f"{t}.npz"
    if digest(path) != ref["files"][str(t)]:
        raise ValueError("Wrong archive")
    with np.load(path, allow_pickle=False) as z:
        archive.aligned(z, info, t, ref["method"])
        return z["masks"][:, 0].reshape(len(textures.REPEATS), -1, 128, 16)


def verify(expected: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    if (
        b.shape != m.shape
        or b.ndim != 3
        or b.shape[1:] != (128, 128)
        or not np.isfinite(b).all()
        or not np.isfinite(m).all()
    ):
        raise ValueError("Incorrect map shape")
    pack = np.packbits(b >= 20, axis=-1)
    if not np.array_equal(pack, expected):
        raise ValueError(
            f"Different r29a at {np.count_nonzero(pack != expected)} mask bytes"
        )
    return np.packbits(m >= 20, axis=-1)


@torch.inference_mode()
def predict(root: Path) -> None:
    weather.init()
    model = replay.Generator("mps")
    src = risk_maps.Parents(root, GROUP)
    plan = satellite.PLANS[GROUP]
    info = src.parent.ref.info
    known = archive.complete(root, info, plan, "weather", draft.WEATHER[GROUP])
    out = origin(root)
    out.mkdir(exist_ok=True)
    ref = archive.read(textures.folder(root) / "receipt.json", HISTORIC)
    if set(src.issues) != set(map(int, ref["files"])):
        raise ValueError("Missing cases")
    spec = freeze(out / "method.json", policy())
    files = {}
    start = time.monotonic()
    for i, t in enumerate(src.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Storage reserve")
        pair, x = src.get(t)
        control = historical(root, info, t, ref)
        dest = out / f"{t}.npz"
        if not dest.exists():
            driver = weather.drivers.Driver.load(root, t)
            path, _, _ = archive.check(root, info, plan, t, "weather", known[str(t)])
            with np.load(path, allow_pickle=False) as z:
                w = z["weather"].reshape(*pair.b.shape, 14)
                noise = z["noise"]
            seeds = np.empty((len(textures.REPEATS), *noise.shape), "f")
            for j, (s, h) in enumerate(cases.pairs(info, t)):
                seeds[:, j] = textures.repeat(
                    t, s, h, tuple(info["centers"][s]), driver, noise[j]
                )[:, 0]
            predictions = []
            for j, draw in enumerate(seeds):
                b, m = native_draw.draw(
                    model,
                    t,
                    pair.h,
                    w,
                    draw.reshape(pair.b.shape),
                    pair.mask,
                    pair.p.astype("f"),
                    x,
                )
                predictions.append(verify(control[j], b, m))
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    site=pair.s,
                    lead=pair.h,
                    method=spec,
                    issue=t,
                    matched=np.stack(predictions),
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            if (
                str(z["method"]) != spec
                or int(z["issue"]) != t
                or not np.array_equal(z["site"], pair.s)
                or not np.array_equal(z["lead"], pair.h)
                or z["matched"].shape != control.shape
            ):
                raise ValueError("Bad alternate sequence")
        files[str(t)] = digest(dest)
        LOG.info(
            "%d/%d issue %d four draws agree with historical r29a %.1fs",
            i,
            len(src.issues),
            t,
            time.monotonic() - start,
        )
    LOG.info(
        "Archive %s", freeze(out / "receipt.json", {"method": spec, "files": files})
    )


def evaluate(root: Path, pin: str) -> None:
    parent = transfer.Fixed(root, GROUP, risk_maps.PARENTS[GROUP])
    out = origin(root)
    rec = archive.read(out / "receipt.json", pin)
    ref = archive.read(textures.folder(root) / "receipt.json", HISTORIC)
    if archive.read(out / "method.json", rec["method"]) != policy() or set(
        parent.issues
    ) != set(map(int, rec["files"])):
        raise ValueError("Changed recipe")
    labels = arrays.receipt(root, GROUP, "outcomes", arrays.OUTCOMES[GROUP])
    data = {"base": [], "fixed": []}
    dates = []
    for t in parent.issues:
        s, h, b, m, mask = parent.get(t)
        hist = historical(root, parent.ref.info, t, ref)
        _, pred = arrays.read_file(out, rec, t, "matched", (s, h))
        _, y = arrays.read_file(
            root / "unified" / GROUP / "outcomes", labels, t, "y", (s, h)
        )
        ids = np.flatnonzero((np.isfinite(y) & mask).any((1, 2)))
        dates.extend((t, h[i]) for i in ids)
        for k, a, z in (("base", b, hist), ("fixed", m, pred)):
            flags = np.unpackbits(z, axis=-1)
            for i in ids:
                data[k].append(
                    np.stack(
                        [
                            texture_score.record(a[i], 20 * v, y[i], mask[i])
                            for v in flags[:, i]
                        ]
                    )
                )
    d, h = np.array(dates).T
    results = {}
    for band, use in (("13-35", h < 36), ("36-60", h >= 36)):
        results[band] = {}
        for k, rows in data.items():
            scores = np.stack(rows)[use]
            # Total by cell-draw, resample all four repetitions together.
            results[band][k] = {
                "pooled": texture_score.summary(d[use], scores.sum(1)),
                "by_seed": {
                    tag: texture_score.summary(d[use], scores[:, i])
                    for i, tag in enumerate(textures.REPEATS)
                },
            }
    LOG.info(
        "Independent variability %s",
        freeze(
            out / "results.json",
            {
                "pin": pin,
                "labels": arrays.OUTCOMES[GROUP],
                "bands": results,
                "count_unit": "paired cell-draws",
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify")
    a = p.parse_args()
    if a.verify:
        evaluate(a.root, a.verify)
    else:
        predict(a.root)
