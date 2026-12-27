"""Refit the FART temperature residual using correctly located terrain.

The subset, airport interpolator and QC are identical to the deployed fit.
Do not read the separate CRN archive here. Reject a change to the station
selection or to the historical fit before changing the sampler.
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import partial
from pathlib import Path

import numpy as np

from pipeline.plains import train_terrain_physics_v2b as ex
from pipeline.plains.coverage import EXTENDED
from pipeline.plains.records import PROCESSED
from scripts.fart_moisture import terrain_static
from scripts.fart_moisture.forecasts import BASE, check, sha

TERRAIN_SHA = "71c47bfd2e278ee5c5717c236df3b579ddd2dcab99c4049431f2c461b9cdb3f6"
LOG = logging.getLogger(__name__)


def samples(
    folder: Path, year: int, features: np.ndarray | None, *, reserve: bool = False
) -> tuple[tuple[np.ndarray, ...], dict]:
    if year not in (2024, 2025) or not EXTENDED:
        raise ValueError("Require the original training years and extended grid")
    paths = sorted(folder.glob(f"{year}*.npy"))
    if len(paths) != {2024: 120, 2025: 239}[year]:
        raise ValueError("Mismatched CWOP archives")
    # With 239 available days/hours the original integer stride was 1.
    # Reserve the remaining 119 files for a separate transfer check.
    if reserve and year != 2025:
        raise ValueError("No reserved 2024 files")
    paths = paths[120:] if reserve else paths[:120]
    path = PROCESSED / f"surface-{year}.npy"
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    start = ex.parse_date(f"{year}-01-01")
    result = ex._collect_cwop_with_dist(
        paths,
        np.load(BASE / "terrain.npy", allow_pickle=False),
        ex._build_static_rasters() if features is None else {},
        data,
        start,
        max_files=120,
        sample_static=None
        if features is None
        else partial(terrain_static.sample, features),
    )
    metadata = {f.name: sha(f) for f in [path, *paths]}
    return result, metadata


def metrics(err: np.ndarray, distance: np.ndarray) -> dict:
    out = {}
    for name, ok in [
        ("all", distance >= 0),
        ("near", distance < 25),
        ("middle", (distance >= 25) & (distance < 50)),
        ("far", distance >= 50),
    ]:
        q = err[ok].astype(float)
        if not len(q) or not np.isfinite(q).all():
            raise ValueError("Incomplete evaluation")
        out[name] = {
            "n": len(q),
            "mae": float(abs(q).mean()),
            "bias": float(q.mean()),
            "rmse": float(np.sqrt(np.mean(q * q))),
        }
    return out


def select(train: tuple, dev: tuple) -> tuple[dict, np.ndarray]:
    """Use original grid search with the original distant-station restriction."""
    x, y, _, _ = train
    vx, vy, _, dist = dev
    far = dist >= 50
    ceiling = abs(vy[far]).mean() + 0.002
    best = float(abs(vy).mean())
    coef = np.zeros(x.shape[1], "f")
    selected = {"penalty": 1000.0, "strength": 0.0, "d0": 15.0, "s": 15.0}
    scales = {
        (d, s): ex.taper_weight(dist, d, s) for d in ex.D0_GRID for s in ex.S_GRID
    }
    for penalty in ex.LAMBDA_GRID:
        fit = ex._ridge_fit(x, y, penalty)
        prediction = vx @ fit
        for (d0, s), taper in scales.items():
            resp = prediction * taper
            for strength in ex.ALPHA_GRID:
                err = abs(vy - np.clip(strength * resp, -ex.CLAMP_F, ex.CLAMP_F))
                value = float(err.mean())
                if value < best and err[far].mean() <= ceiling:
                    selected = {
                        "penalty": penalty,
                        "strength": strength,
                        "d0": d0,
                        "s": s,
                    }
                    coef = fit * strength
                    best = value
    return selected, coef


def fit(root: Path, folder: Path) -> None:
    if sha(root / "terrain.npy") != TERRAIN_SHA or (root / "candidate.json").exists():
        raise ValueError("Existing results or invalid terrain")
    model = BASE.parent / "fart-terrain-v2b"
    check(BASE)
    check(model)
    with np.load(model / "terrain_physics_v2b.npz", allow_pickle=False) as f:
        deployed = f["coef_t"]
        d0, s, clamp = (float(f[k]) for k in ("d0_km", "s_km", "clamp_f"))
    path = root / "terrain.npy"
    meta = {
        "geometry": terrain_static.GEOMETRY_SHA,
        "terrain": TERRAIN_SHA,
        "clamp": ex.CLAMP_F,
        "comparison": {},
    }
    reference = None
    for mode, features in [
        ("legacy", None),
        ("aligned", np.load(path, mmap_mode="r", allow_pickle=False)),
    ]:
        sets = []
        inputs = {}
        for year in (2024, 2025):
            arr, files = samples(folder, year, features)
            inputs[str(year)] = files
            sets.append(arr)
            LOG.info("%s %d %d matched rows", mode, year, len(arr[1]))
        tr, dev = sets
        spec, coef = select(tr, dev)
        if mode == "legacy":
            if not np.array_equal(coef, deployed) or (
                spec["d0"],
                spec["s"],
                ex.CLAMP_F,
            ) != (d0, s, clamp):
                raise ValueError("Legacy selection changed")
            reference = sets
            meta.update(inputs=inputs, train=len(tr[1]), dev=len(dev[1]))
            meta["comparison"]["uncorrected"] = metrics(dev[1], dev[3])
        elif inputs != meta["inputs"] or not all(
            np.array_equal(a, b, equal_nan=True)
            for new, ref in zip(sets, reference, strict=True)
            for a, b in zip(new[1:], ref[1:], strict=True)
        ):
            raise ValueError("Unpaired station data")
        x, t, _, dist = dev
        corr = np.clip(
            (x @ coef) * ex.taper_weight(dist, spec["d0"], spec["s"]),
            -ex.CLAMP_F,
            ex.CLAMP_F,
        )
        scores = metrics(t - corr, dist)
        LOG.info("%s %s %s", mode, spec, scores["all"])
        meta["comparison"][mode] = scores
        meta[mode] = {"settings": spec, "coef": coef.tolist()}
    (root / "candidate.json").write_text(
        json.dumps(meta, allow_nan=False, sort_keys=True, indent=1) + "\n"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    fit(args.root, args.folder)
