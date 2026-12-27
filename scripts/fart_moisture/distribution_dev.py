"""Compare parametric structure on archived FART development forecasts only."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import metrics, placement, samples, spatial_fit
from scripts.fart_moisture.distribution import Structure, Synthesis, probabilities
from scripts.fart_moisture.distribution_cache import (
    ORDER,
    PREDICTORS,
    SEED,
    VERSION,
    WEIGHTS,
)
from scripts.fart_moisture.environment import STRIDE, TILE
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def cases(src: Path):
    meta = json.loads((src / "index.json").read_bytes())
    if (
        meta["code"] != spatial_fit.code()
        or meta["version"] != VERSION
        or meta["mode"] != "dev"
        or meta["calendar"] != samples.PLAN_HASH["main"]
        or meta["simple"] != WEIGHTS
        or meta["seed"] != SEED
    ):
        raise ValueError("Unexpected development cache")
    count = 0
    for name, sig in sorted(meta["files"].items()):
        path = src / name
        if Path(name).name != name or sha(path) != sig:
            raise ValueError("Changed development file")
        with np.load(path, allow_pickle=False) as f:
            values = {k: f[k] for k in f.files}
        for i, t in enumerate(values["valid"]):
            if not 482136 <= int(t) < 490896:
                raise ValueError("Outside development year")
            yield {k: a[i] for k, a in values.items()}
            count += 1
    if count != meta["n"]:
        raise ValueError("Missing predictions")


def run(src: Path, config: Path, dest: Path, limit: int) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    settings = json.loads(config.read_bytes())
    designs = {
        k: (PREDICTORS.index(d["mode"]), Synthesis(**d["parameters"]))
        for k, d in settings.items()
    }
    if set(designs) & set(ORDER):
        raise ValueError("Duplicate designs")
    methods = (*ORDER, *designs)
    rows = []
    start = time.monotonic()
    for r in cases(src):
        pre = r["reference"]
        state = Structure.prepare(r["support"], r["noise"], pre[2], r["wx"])
        layers = {
            i: probabilities(
                r["forecast"][i].astype("f"),
                r["coarse"],
                (TILE, TILE),
                TILE // 2 % STRIDE,
            )
            for i in {t for t, _ in designs.values()}
        }
        maps = np.stack(
            [*pre, *[s.predict(state, layers[i]) for i, s in designs.values()]]
        )
        pair = metrics.Match(r["observed"], maps[0])
        rows.append(
            {
                "valid": r["valid"],
                "leads": r["lead"],
                "sites": r["name"],
                "at": r["at"],
                "scores": np.stack([pair.score(m) for m in maps]),
                "placement": placement.matched(pair, maps),
                "vs_profiles": placement.matched(pair, maps[1:]),
                "vs_wider": placement.matched(pair, maps[2:]),
            }
        )
        if len(rows) % 200 == 0:
            LOG.info("%d %.1fs", len(rows), time.monotonic() - start)
        if limit and len(rows) >= limit:
            break
    meta = {
        "cache": sha(src / "index.json"),
        "config": sha(config),
        "parameters": {k: [PREDICTORS[i], asdict(v)] for k, (i, v) in designs.items()},
    }
    with dest.open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(meta),
            methods=methods,
            levels=metrics.LEVELS,
            columns=metrics.TOTALS,
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        )
    report = metrics.report(dest, full=False)
    for k in ("short", "late"):
        LOG.info(
            "%d %s FSS33 %s",
            len(rows),
            k,
            [
                round(r["fss33"], 4) if r["fss33"] else None
                for r in report.get(k, {}).get("20", {}).values()
            ],
        )
    LOG.info("Finished %.1fs", time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.src, a.config, a.output, a.limit)
