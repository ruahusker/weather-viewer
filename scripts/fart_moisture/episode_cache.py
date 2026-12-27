"""Predict paired histories without reading the verifying radar.

Compute from one launch per adjacent sequence. Store common forecast inputs
once for experiments on 2025. The later challenge uses its own fixed
roster. Both modes read only predictions and station geography.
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

from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import (
    following_inputs,
    replay,
    samples,
    sequence_run,
    spatial_fit,
    spatial_score,
)
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.distribution_cache import MAPS, ORDER
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.spatial_maps import WEIGHTS, reference

LOG = logging.getLogger(__name__)
VERSION = 1
BATCH = 4


def roster(root: Path, split: str) -> list:
    if split == "dev":
        paths = [
            (name, job, 2)
            for name, items in samples.plan(root, "dev").items()
            for job, _ in items
            if job["lead"] in (24, 36, 48, 60)
        ]
        if len(paths) != 6584 or any(j["year"] != 2025 for _, j, _ in paths):
            raise ValueError("Missing training dates")
    elif split == "future":
        jobs = following_inputs.roster(root)
        paths = sorted(
            [(p["site"], j, 3) for j in jobs if j["offset"] == 2 for p in j["sites"]],
            key=lambda x: (x[0], x[1]["issue"], x[1]["lead"]),
        )
        if len(paths) != 6000 or any(j["year"] != 2026 for _, j, _ in paths):
            raise ValueError("Missing test dates")
    else:
        raise ValueError("Unknown calendar")
    keys = {(s, j["issue"], j["lead"] - k) for s, j, n in paths for k in range(n)}
    if len(keys) != sum(n for s, j, n in paths):
        raise ValueError("Duplicate weather hours")
    return paths


class Issuer:
    def __init__(self, root: Path, weights: Path, fits: Path, device: str):
        self.root = root
        self.device = device
        self.net, self.receipts = spatial_score.load(fits, "field_path", device)
        self.simple = reference(weights)
        self.generator = replay.Generator(device)
        self.weights = env.Weights()
        self.current = None
        self.area = None

    def path(self, site: str, job: dict, count: int) -> list:
        if self.current != site:
            self.current = site
            self.area = env.Area(self.weights, following_inputs.center(site))
        return ep.forecast(self.area, self.root, job, count)

    @torch.inference_mode()
    def predict(self, paths: list, debug: bool = False) -> dict:
        cases = []
        for site, job, count in paths:
            cycle = self.path(site, job, count)
            if debug:
                ep.compare(self.root, site, job, cycle[-1])
            noise = sequence_run.spin(site, job["issue"], cycle[0].weather.flow)
            for i, a in enumerate(cycle):
                x = a.weather
                if i:
                    sequence_run.advect(noise, sequence_run.weather_wind(x.flow[-1]))
                if (
                    x.valid != job["valid"] + i - count + 1
                    or x.valid - x.lead != job["issue"]
                ):
                    raise ValueError("Mismatched sequence")
                cases.append((site, i, a, noise.field))
        predictors = tuple(
            spatial_fit.tensor(np.stack(values).astype("f2"), self.device)
            for values in zip(*(a.inputs for _, _, a, _ in cases), strict=True)
        )
        p = spatial_score.probability(self.net, predictors)
        rows = []
        args = ([], [], [])
        for (site, k, a, z), prob in zip(cases, p, strict=True):
            x = a.weather
            levels = {"soundings": self.simple.predict(x.profile), "field_path": prob}
            inputs = x.prepare(MAPS, {n: x.expand(v) for n, v in levels.items()}, z)
            for buf, v in zip(args, inputs, strict=True):
                buf.extend(v)
            rows.append(
                {
                    "name": site,
                    "valid": x.valid,
                    "lead": x.lead,
                    "offset": k,
                    "at": x.at,
                    "support": x.support,
                    "coarse": x.interpolate.mask,
                    "noise": z.astype("f2"),
                    "forecast": np.stack(list(levels.values())).astype("f2"),
                    "wx": x.fine[..., [0, 1, 2, 10, 11]].astype("f2"),
                    "surface": x.fine[SUBSET][..., 3:10].astype("f2"),
                    "near": x.fine[..., 12:14].astype("f2"),
                    "columns": a.tendency.astype("f2"),
                    "air": a.levels,
                }
            )
        refs = self.generator.apply(*args).reshape(
            len(rows), len(ORDER), env.TILE, env.TILE
        )
        if not np.isfinite(refs).all():
            raise ValueError("Missing forecast")
        return {
            "reference": refs,
            **{k: np.stack([item[k] for item in rows]) for k in rows[0]},
        }


def check(path: Path, signature: str, group: list) -> None:
    with np.load(path, allow_pickle=False) as z:
        expect = [
            (s, j["valid"] - n + k + 1, j["lead"] - n + k + 1, k)
            for s, j, n in group
            for k in range(n)
        ]
        seen = list(zip(z["name"], z["valid"], z["lead"], z["offset"], strict=True))
        if str(z["identity"]) != signature or seen != expect:
            raise ValueError("Different pilot or archive")


def run(root: Path, folder: Path, issuer: Issuer, split: str, limit: int) -> None:
    plan = roster(root, split)
    if limit:
        plan = plan[:limit]
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "receipt.json"
    record = {
        "version": VERSION,
        "calendar": sha(root / ("main.json" if split == "dev" else "design.json")),
        "split": split,
        "limit": limit,
        "batch": BATCH,
        "count": len(plan),
        "device": issuer.device,
        "sources": sequence_run.methods()
        | {
            n: sha(Path(__file__).with_name(n + ".py"))
            for n in (
                "episode_cache",
                "episode_weather",
                "column_change",
                "distribution_cache",
                "following_inputs",
            )
        },
        "weights": WEIGHTS,
        "fits": issuer.receipts,
        "order": list(ORDER),
    }
    key = sequence_run.digest(record)
    signature = folder / "identity.json"
    content = json.dumps(record, indent=1, sort_keys=True) + "\n"
    if signature.exists():
        if signature.read_text() != content:
            raise ValueError("Forecast setup differs")
    else:
        signature.write_text(content)
    files = {}
    start = time.monotonic()
    for i in range(0, len(plan), BATCH):
        if shutil.disk_usage(folder).free < 17 * 2**30:
            raise OSError("Insufficient reserve")
        group = plan[i : i + BATCH]
        path = folder / f"b{i:04d}.npz"
        if not path.exists():
            if receipt.exists():
                raise ValueError("Previously completed forecast changed")
            data = issuer.predict(
                group, debug=split == "dev" and (i < 2 * BATCH or i % 600 == 0)
            )
            with path.with_suffix(".part").open("wb") as fp:
                np.savez_compressed(fp, identity=key, **data)
            path.with_suffix(".part").replace(path)
        check(path, key, group)
        files[path.name] = sha(path)
        if i % (15 * BATCH) == 0 or i + BATCH >= len(plan):
            LOG.info(
                "%s %d/%d paths, %.1fs elapsed %.1f GiB free",
                split,
                min(i + BATCH, len(plan)),
                len(plan),
                time.monotonic() - start,
                shutil.disk_usage(folder).free / 2**30,
            )
    text = (
        json.dumps({"identity": key, "files": files}, indent=1, sort_keys=True) + "\n"
    )
    if receipt.exists() and receipt.read_text() != text:
        raise ValueError("Changed archive")
    receipt.write_text(text)
    LOG.info("Saved %s", sha(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("fits", type=Path)
    p.add_argument("split", choices=("dev", "future"))
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    engine = Issuer(args.root, args.weights, args.fits, args.device)
    run(args.root, args.dest, engine, args.split, args.limit)
