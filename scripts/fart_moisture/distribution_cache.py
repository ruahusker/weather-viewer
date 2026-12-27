"""Save matched development ingredients for rapid experiments on echo structure.

The three SharpNet maps, forecast probabilities and advected noise come from
the same launch. Outcomes are acquired separately only after prediction.
This command is restricted to the 2025 development set.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import replay, samples, spatial_fit, spatial_score
from scripts.fart_moisture.environment import TILE
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.spatial_maps import FIXED, SEED, WEIGHTS, Weather, reference

LOG = logging.getLogger(__name__)
PREDICTORS = ("soundings", "field_path")
MAPS = {
    "soundings": ("soundings", FIXED),
    "P170": ("field_path", replace(FIXED, center=0.17)),
}
ORDER = ("r27e", *MAPS)
VERSION = 1


def probability(root: Path, source: Path, device: str) -> tuple[dict, dict]:
    data = spatial_fit.read(source, "dev")
    models, hashes = spatial_score.load(root, "field_path", device)
    out = {}
    for j in range(0, len(data), spatial_fit.BATCH):
        ix = slice(j, j + spatial_fit.BATCH)
        p = spatial_score.probability(models, data.batch(ix, device))
        for site, index, layer in zip(data.names[ix], data.index[ix], p, strict=True):
            k = (str(site), int(index[0]), int(index[1]))
            if k in out:
                raise ValueError("Duplicate issue")
            out[k] = layer.copy()
    if len(out) != spatial_fit.RECORDS["dev"][0]:
        raise ValueError("Unmatched launch count")
    return out, hashes


def generate(
    root: Path,
    directory: Path,
    source: Path,
    weights: Path,
    device: str,
    batch: int,
    divisor: int,
    offset: int,
) -> None:
    start = time.monotonic()
    if not 0 <= offset < divisor or not 1 <= batch <= 24:
        raise ValueError("Invalid partition")
    target = directory / f"dev-{offset:02d}-{divisor:02d}"
    target.mkdir(exist_ok=True)
    manifest = target / "index.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    all_jobs = [
        (job, site)
        for items in samples.plan(root, "dev").values()
        for job, site in items
    ]
    items = all_jobs[offset::divisor]
    fitted, receipts = probability(directory, source, device)
    if len(all_jobs) != len(fitted) or any(
        (s["site"], j["issue"], j["lead"]) not in fitted for j, s in all_jobs
    ):
        raise ValueError("Calendar mismatch")
    LOG.info("Matched %d cases %.2fs", len(all_jobs), time.monotonic() - start)
    simple = reference(weights)
    generator = replay.Generator(device)
    meta = {
        "version": VERSION,
        "code": spatial_fit.code(),
        "mode": "dev",
        "calendar": samples.PLAN_HASH["main"],
        "fitted": receipts,
        "simple": WEIGHTS,
        "device": device,
        "seed": SEED,
        "divisor": divisor,
        "offset": offset,
        "n": len(items),
        "files": {},
    }
    for i in range(0, len(items), batch):
        group = items[i : i + batch]
        buffers = ([], [], [])
        grid = []
        for job, site in group:
            name = site["site"]
            x = Weather.load(root, name, job)
            probs = {
                "soundings": simple.predict(x.profile),
                "field_path": fitted[(name, job["issue"], job["lead"])],
            }
            z = replay.noise(job, name, x.flow, SEED)
            for dest, y in zip(
                buffers,
                x.prepare(MAPS, {k: x.expand(v) for k, v in probs.items()}, z),
                strict=True,
            ):
                dest.extend(y)
            grid.append(
                {
                    "at": x.at,
                    "noise": z,
                    "support": x.support,
                    "coarse": x.interpolate.mask,
                    "forecast": np.stack([probs[v] for v in PREDICTORS]),
                    "wx": x.fine[..., [0, 1, 2, 10, 11]],
                }
            )
        maps = generator.apply(*buffers).reshape(len(group), len(ORDER), TILE, TILE)
        for (job, site), row, p in zip(group, grid, maps, strict=True):
            obs = samples.observed(job, site, row["at"])
            if not np.isfinite(p).all() or not np.isfinite(obs).any():
                raise ValueError("Missing observation support or invalid prediction")
            row.update(
                reference=p,
                observed=obs,
                valid=job["valid"],
                lead=job["lead"],
                name=site["site"],
            )
        path = target / f"{i:05d}.npz"
        stored = {k: np.stack([r[k] for r in grid]) for k in grid[0]}
        for key in ("wx", "forecast", "noise"):
            stored[key] = stored[key].astype("f2")
        # Preserve exact threshold crossings in both forecast and radar.
        with path.open("wb") as f:
            np.savez_compressed(f, **stored)
        meta["files"][path.name] = sha(path)
        if not i or (i + batch) % (batch * 10) == 0 or i + batch >= len(items):
            LOG.info(
                "%d/%d %.1fs",
                min(i + batch, len(items)),
                len(items),
                time.monotonic() - start,
            )
    manifest.write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--divisor", type=int, default=6)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(2)
    generate(
        a.root, a.directory, a.source, a.weights, a.device, a.batch, a.divisor, a.offset
    )
