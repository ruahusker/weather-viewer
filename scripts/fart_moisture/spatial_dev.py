"""Compare learned spatial fields through the full 3 km generator on 2025."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.moisture_echo import THRESHOLDS, Conditioning
from scripts.fart_moisture import metrics, placement, replay, samples
from scripts.fart_moisture.environment import TILE
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.spatial_maps import FIXED, SEED, WEIGHTS, Weather, reference
from scripts.fart_moisture.spatial_net import MODES

LOG = logging.getLogger(__name__)


def predictions(
    directory: Path, info: dict, name: str, items: list
) -> dict[str, np.ndarray]:
    path = directory / f"{name}.npz"
    if info["split"] != "dev" or info["saved"][path.name] != sha(path):
        raise ValueError("Mismatched development predictions")
    with np.load(path) as f:
        if str(f["site"]) != name or not np.array_equal(
            f["index"],
            np.array(
                [(job["issue"], job["lead"], job["valid"]) for job, site in items]
            ),
        ):
            raise ValueError("Mismatched rows")
        return {k: f[k].astype("f") for k in MODES}


def settings(path: Path | None) -> dict[str, tuple[str, Conditioning]]:
    if not path:
        return {"soundings": ("soundings", FIXED), **{k: (k, FIXED) for k in MODES}}
    config = json.loads(path.read_bytes())
    result = {"soundings": ("soundings", FIXED)}
    for name, value in config.items():
        if name in ("r27e", "soundings") or value["mode"] not in (
            *MODES,
            "blend",
            "soundings",
        ):
            raise ValueError("Unknown experiment")
        result[name] = (value["mode"], Conditioning(**value["parameters"]))
    return result


def select(coverage: dict) -> None:
    coverage["blend"] = 0.5 * (coverage["soundings"] + coverage["field_path"])


def run(
    root: Path,
    directory: Path,
    weights: Path,
    output: Path,
    conditions: Path | None,
    device: str,
    batch: int,
    limit: int,
    divisor: int,
) -> None:
    if not 1 <= batch <= 24 or divisor < 1 or output.exists():
        raise ValueError("Check settings or existing output")
    start = time.monotonic()
    plan = samples.plan(root, "dev")
    bundle = json.loads((directory / "scores.json").read_bytes())
    calibration = reference(weights)
    models = settings(conditions)
    methods = ["r27e", *models]
    modes = sorted({k for k, _ in models.values()})
    generator = replay.Generator(device)
    rows = []
    totals = sum(len(v) for v in plan.values())
    prepared = []
    j = 0
    for name, items in plan.items():
        probabilities = predictions(directory, bundle, name, items)
        for r, (job, site) in enumerate(items):
            if j % divisor == 0:
                prepared.append(
                    (job, site, {k: v[r].copy() for k, v in probabilities.items()})
                )
            j += 1
        if limit and len(prepared) >= limit:
            break
    if limit:
        prepared = prepared[:limit]
    elif divisor == 1 and len(prepared) != 8230:
        raise ValueError("Calendar is incomplete")
    LOG.info("Development cases %d/%d methods %s", len(prepared), totals, methods)
    for k in range(0, len(prepared), batch):
        group = prepared[k : k + batch]
        buffers = ([], [], [])
        sources = []
        for job, site, maps in group:
            x = Weather.load(root, site["site"], job)
            cover = {m: x.expand(v) for m, v in maps.items()}
            cover["soundings"] = x.expand(calibration.predict(x.profile))
            select(cover)
            sources.append((x.at, cover))
            noise = replay.noise(job, site["site"], x.flow, SEED)
            for dest, y in zip(buffers, x.prepare(models, cover, noise), strict=True):
                dest.extend(y)
        results = generator.apply(*buffers).reshape(
            len(group), len(methods), TILE, TILE
        )
        for (job, site, _), (at, cover), estimates in zip(
            group, sources, results, strict=True
        ):
            obs = samples.observed(job, site, at)
            pair = metrics.Match(obs, estimates[0])
            errors = [
                np.square(
                    cover[m][pair.valid] - pair.target[pair.valid].astype("f")
                ).sum(0, dtype=float)
                for m in modes
            ]
            rows.append(
                {
                    "valid": job["valid"],
                    "leads": job["lead"],
                    "sites": site["site"],
                    "at": at,
                    "largest": metrics.largest_echo(obs),
                    "scores": np.stack([pair.score(x) for x in estimates]),
                    "placement": placement.matched(pair, estimates),
                    "vs_profiles": placement.matched(pair, estimates[1:]),
                    "brier": np.stack(errors),
                    "reliability": np.stack(
                        [
                            metrics.reliability(
                                cover[m][pair.valid], pair.target[pair.valid]
                            )
                            for m in modes
                        ]
                    ),
                }
            )
        n = len(rows)
        if not k or n % (batch * 15) == 0 or n == len(prepared):
            LOG.info(
                "%d/%d %.2fs %.2fms per map",
                n,
                len(prepared),
                time.monotonic() - start,
                1000 * (time.monotonic() - start) / (n * len(methods)),
            )
    spec = {
        "seed": SEED,
        "device": device,
        "methods": {
            k: {"mode": m, "parameters": asdict(c)} for k, (m, c) in models.items()
        },
        "fit": bundle["models"],
        "forecast": sha(directory / "scores.json"),
        "reference": WEIGHTS,
        "selection": "dev",
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(spec),
            methods=methods,
            modes=modes,
            levels=THRESHOLDS,
            columns=metrics.TOTALS,
            bin_edges=metrics.BIN_EDGES,
            **{k: np.stack([v[k] for v in rows]) for k in rows[0]},
        )
    output.with_suffix(".part").replace(output)
    info = metrics.report(output, full=False)
    for group in ("late", "short"):
        if group in info:
            for m in methods:
                LOG.info(
                    "%s %s 20dBZ FSS %s bias %s",
                    group,
                    m,
                    info[group]["20"][m]["fss33"],
                    info[group]["20"][m]["bias"],
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("probabilities", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--conditions", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--divisor", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(
        a.root,
        a.probabilities,
        a.weights,
        a.output,
        a.conditions,
        a.device,
        a.batch,
        a.limit,
        a.divisor,
    )
