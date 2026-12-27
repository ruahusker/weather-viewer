"""Issue paired, unedited simulated reflectivity from the same FART generator.

The only treatment is precipitation conditioning BEFORE sampling. No forecast
pixel is filled, displaced or weakened after generation. The control uses
the original r29 probabilities, rates, weather, weights and texture seed.
The two alternative forecasts use identical conditioning with and without
the hydrostatic forecast as a predictor. Measurements are unavailable here.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import instant
from scripts.fart_analysis import growth, ingredients, moist_learn, rain_fields
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import SHARP

LOG = logging.getLogger(__name__)
PRED = "30ed0c6a17efacd6ba1f893b2188c11da769ff78bba61fd36c3384f5be4241d2"
ARMS = ("original", "columns", "moist")


def validation(root: Path, tag: str) -> tuple:
    src = root / "moist" / tag / "learn"
    data = read(src / "receipt.json")
    method = read(src / "method.json")
    if (
        digest(src / "method.json") != data["method"]
        or method["code"] != digest(Path(moist_learn.__file__))
        or method["modes"] != list(ARMS[1:])
        or digest(src / "validation.npz") != data["maps"]
    ):
        raise ValueError("Unexpected forecasts")
    with np.load(src / "validation.npz", allow_pickle=False) as z:
        if str(z["pin"]) != data["method"]:
            raise ValueError("Wrong receipt")
        a = {k: z[k] for k in z}
    if a["p"].shape != (11664, 25, 25, 2, 2) or not np.isfinite(a["p"]).all():
        raise ValueError("Incomplete guidance")
    return a, digest(src / "receipt.json")


def adjust(raw: np.ndarray, p: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # A predicted echo fraction is not a point rain probability. Ease in
    # the new conditioning over a band of probabilities. Retain residual
    # original detail and allow very low new support to taper false rain.
    a = raw.copy()
    wet, core = p[..., 0], np.minimum(p[..., 1], p[..., 0])
    support = np.clip((wet - 0.09) / 0.14, 0, 1)
    support = support**2 * (3 - 2 * support)
    dry = 0.28 * np.clip((0.08 - wet) / 0.065, 0, 1)
    pop = (0.10 + 1.45 * wet + 0.4 * core).clip(0, 0.85)
    rate = (1.75 * wet + 7.0 * core) / 25.4
    for k, target in enumerate((pop, rate)):
        v = a[..., k]
        a[..., k] = np.where(
            valid, v * (1 - dry) + support * np.maximum(target - v, 0), 0
        )
    return a


def pack(a: dict, p: np.ndarray, net: replay.Generator) -> np.ndarray:
    args = ([], [], [])
    n = len(a["lead"])
    for j in range(n):
        h = int(a["lead"][j])
        when = instant(int(a["valid"][j]))
        scalar = gen.make_scalar_cond(h, 0.0, when.hour, when.timetuple().tm_yday)
        x = a["weather"][j].astype("f")
        generated = [x]
        for k in range(2):
            prob = growth.expand(p[j, :, :, k, :], a["coarse"][j])
            generated.append(adjust(x, prob, a["support"][j]))
        for fields in generated:
            prior = gen.smooth_prior_from_env(*np.moveaxis(fields[..., :3], -1, 0))
            args[0].append(replay.channel(fields, h, prior))
            args[1].append(scalar)
            args[2].append(a["noise"][j])
    batch = rain_fields.BATCH
    output = np.concatenate(
        [
            net.apply(*(v[j : j + batch] for v in args))
            for j in range(0, n * len(ARMS), batch)
        ]
    )
    x = output.reshape(n, len(ARMS), 128, 128)
    if not np.isfinite(x).all():
        raise ValueError("Invalid generated reflectivity")
    return np.where(a["support"][:, None], x, gen.CLEAR_DBZ).astype("f")


def run(root: Path, tag: str, device: str, limit: int) -> None:
    v, receipt = validation(root, tag)
    path, rec = rain_fields.source(ingredients.records(root, 2025), 2025)
    if digest(path / "receipt.json") != PRED or set(rec["files"]) != set(v["key"]):
        raise ValueError("Changed pre-generation archive")
    folder = root / "moist" / tag / "forecast"
    folder.mkdir(exist_ok=True)
    sig = freeze(
        folder / "method.json",
        {
            "validation": receipt,
            "forecast": PRED,
            "weights": digest(SHARP / "sharp_best.pt"),
            "generator": digest(Path(gen.__file__)),
            "application": digest(Path(replay.__file__)),
            "code": digest(Path(__file__)),
            "arms": ARMS,
            "device": device,
            "batch": rain_fields.BATCH,
        },
    )
    net = replay.Generator(device)
    files = {}
    begin = time.monotonic()
    count = 0
    for i, (key, pin) in enumerate(sorted(rec["files"].items()), 1):
        dest = folder / key
        rows = np.flatnonzero(v["key"] == key)
        if not dest.exists():
            a = rain_fields.read(
                path / key,
                pin,
                rec["manifest"],
                ("weather", "lead", "valid", "name", "support", "coarse", "noise"),
            )
            for k in ("valid", "lead", "name"):
                if not np.array_equal(a[k], v["site" if k == "name" else k][rows]):
                    raise ValueError("Different weather or issue")
            z = pack(a, v["p"][rows], net)
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, maps=z, identity=sig, source=pin)
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if (
                str(f["source"]) != pin
                or str(f["identity"]) != sig
                or f["maps"].shape != (len(rows), 3, 128, 128)
            ):
                raise ValueError("Different forecast")
        count += len(rows)
        files[key] = digest(dest)
        if i == 1 or i % 60 == 0:
            LOG.info(
                "Generated %d/%d %d frames %.1fs",
                i,
                len(rec["files"]),
                count,
                time.monotonic() - begin,
            )
        if limit and i == limit:
            return
    if count != len(v["key"]):
        raise ValueError("Forecasts missing")
    LOG.info(
        "Generated %d %s",
        count,
        freeze(
            folder / "receipt.json", {"method": sig, "files": files, "count": count}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.tag, a.device, a.limit)
