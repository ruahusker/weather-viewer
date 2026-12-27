"""Issue matched reflectivity fields from the r29 generator on the M5.

Run the production model on the original and corrected atmosphere. A third
call diagnoses the potential for wet areas that the operational precipitation
prior suppresses. All three calls use the same noise and production weights.
This phase does not read observed radar fields.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import Interpolation
from pipeline.plains.observations import instant
from scripts.fart_analysis import column_replay as column
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import SHARP

LOG = logging.getLogger(__name__)
SHAPE = (env.TILE, env.TILE)
BATCH = 18
ARMS = ("r29", "analysis", "potential")


def coarse(mask: np.ndarray) -> Interpolation:
    return Interpolation(mask, SHAPE, env.TILE // 2 % env.STRIDE)


def area(prob: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reduce sampling variance by averaging the paired water and control models."""
    return coarse(mask).interpolate(prob[1].mean(axis=0, dtype="f"))


def potential(
    weather: np.ndarray, prob: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use the expected radar fractions to estimate a plausible raining environment.

    Conditional rates are in mm/h in the four nested reflectivity classes.
    Only these FART predictions and the original launch can change the inputs.
    The resulting wet realization is an upper estimate of storm potential.
    """
    p5, p20, p35, p45 = np.moveaxis(prob, -1, 0)
    wet = (0.28 * p5 + 1.12 * p20 + 0.4 * p35).clip(0, 0.90)
    mm = 0.09 * p5 + 1.65 * p20 + 8.0 * p35 + 21.0 * p45
    x = weather.copy()
    x[..., 0] = np.where(mask, np.maximum(x[..., 0], wet), 0)
    x[..., 1] = np.where(mask, np.maximum(x[..., 1], mm / 25.4), 0)
    prior = gen.smooth_prior_from_env(x[..., 0], x[..., 1], x[..., 2])
    return x, prior


def prepare(row: dict) -> tuple:
    h = int(row["lead"])
    t = instant(int(row["valid"]))
    aux = gen.make_scalar_cond(h, 0.0, t.hour, t.timetuple().tm_yday)
    x = row["weather"].astype("f")
    prior = gen.smooth_prior_from_env(x[..., 0], x[..., 1], x[..., 2])
    original = replay.channel(x, h, prior)
    x[..., 9:12] = row["analysis"]
    atmosphere = replay.channel(x, h, prior)
    y, wet = potential(x, area(row["prob"], row["coarse"]), row["support"])
    return (
        [original, atmosphere, replay.channel(y, h, wet)],
        [aux] * len(ARMS),
        [row["noise"]] * len(ARMS),
    )


def pack(data: dict, model: replay.Generator) -> np.ndarray:
    n = len(data["lead"])
    args = ([], [], [])
    for i in range(n):
        row = {k: v[i] for k, v in data.items()}
        for parts, x in zip(args, prepare(row), strict=True):
            parts.extend(x)
    result = np.concatenate(
        [
            model.apply(*(v[j : j + BATCH] for v in args))
            for j in range(0, len(args[0]), BATCH)
        ]
    )
    result = result.reshape(n, len(ARMS), *SHAPE)
    result = np.where(data["support"][:, None], result, gen.CLEAR_DBZ)
    if result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Bad generator output")
    return result


def source(root: Path, year: int) -> tuple[Path, dict]:
    path = root / "columns" / str(year)
    rec = json.loads((path / "receipt.json").read_bytes())
    manifest = path / "manifest.json"
    info = json.loads(manifest.read_bytes())
    if (
        digest(manifest) != rec["manifest"]
        or info["year"] != year
        or info["code"] != digest(Path(column.__file__))
        or rec["count"] != sum(p[3] for p in info["paths"])
        or set(rec["files"]) != set(column.groups(info["paths"]))
    ):
        raise ValueError("Changed atmosphere")
    return path, rec


def read(path: Path, sha: str, sig: str, fields: tuple | None = None) -> dict:
    if digest(path) != sha:
        raise ValueError("Weather data hash")
    with np.load(path, allow_pickle=False) as z:
        if str(z["identity"]) != sig:
            raise ValueError("Unknown file")
        return {k: z[k] for k in (fields or z.files) if k != "identity"}


def run(root: Path, year: int, device: str) -> None:
    path, rec = source(root, year)
    folder = root / "rain" / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 30 * 1024**3:
        raise RuntimeError("Storage margin")
    network = replay.Generator(device)
    sig = freeze(
        folder / "manifest.json",
        {
            "year": year,
            "device": device,
            "columns": digest(path / "receipt.json"),
            "code": digest(Path(__file__)),
            "generator": digest(Path(gen.__file__)),
            "application": digest(Path(replay.__file__)),
            "weights": digest(SHARP / "sharp_best.pt"),
            "batch": BATCH,
            "arms": ARMS,
        },
    )
    files = {}
    begin = time.monotonic()
    count = 0
    for j, (key, sha) in enumerate(sorted(rec["files"].items()), 1):
        out = folder / key
        if not out.exists():
            data = read(
                path / key,
                sha,
                rec["manifest"],
                (
                    "valid",
                    "lead",
                    "support",
                    "coarse",
                    "noise",
                    "weather",
                    "analysis",
                    "prob",
                ),
            )
            maps = pack(data, network)
            with out.with_suffix(".part").open("wb") as f:
                np.savez(f, identity=sig, maps=maps)
            out.with_suffix(".part").replace(out)
            count += len(maps)
        else:
            with np.load(out, allow_pickle=False) as z:
                if str(z["identity"]) != sig:
                    raise ValueError("Inconsistent forecast")
                count += len(z["maps"])
        files[key] = digest(out)
        if j == 1 or j % 20 == 0 or j == len(rec["files"]):
            LOG.info(
                "%s %d/%d %d maps %.1fs",
                year,
                j,
                len(rec["files"]),
                count,
                time.monotonic() - begin,
            )
    if count != rec["count"]:
        raise ValueError("Incomplete forecasts")
    LOG.info(
        "Generator receipt %s",
        freeze(
            folder / "receipt.json", {"manifest": sig, "count": count, "files": files}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), required=True)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(a.root, a.year, a.device)
