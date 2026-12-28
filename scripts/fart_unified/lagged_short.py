"""Forecast earlier echoes for F04–12 using only two launch-time radar sweeps.

A short-range baseline for the transition study. This projection is deliberately
simpler than the operational tracked blend. Unknown upstream cells stay unknown.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import motion
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    calendar,
    contrast,
    crossfit,
    forecast,
    lagged,
    local,
    network,
    risk_fit,
    train,
    trio_maps,
)

LOG = logging.getLogger(__name__)
RADAR = {
    "train": "cdac063f20e1fda2f824d85fe4c36dece59e3f92d390387c00f2a4dad8d1a502",
    "development": "1ba391133f520eb6fafc40384965b74db99901bea5e6e991987052867882da9e",
}
COUNTS = {"train": 7648, "development": 1371}


def project(readings: np.ndarray, stamps: np.ndarray, h: int) -> np.ndarray:
    if (
        not 4 <= h <= 12
        or readings.shape != (2, 128, 128)
        or stamps.shape != (2, 3)
        or np.isinf(readings).any()
    ):
        raise ValueError("Earlier sweeps required")
    times = stamps[:, 1:].mean(1)
    elapsed = float(times[1] - times[0]) / 60
    age = float(stamps[1, 0] - times[1]) / 3600
    if (
        not 5 <= elapsed <= 35
        or not 0 <= age <= 0.25
        or not np.all(stamps[:, 2] <= stamps[:, 0])
        or np.any(stamps[:, 2] < stamps[:, 1])
    ):
        raise ValueError("Sweep clock reaches beyond launch")
    flow = motion.velocity(readings[0], readings[1], minutes=elapsed)
    z = np.stack(
        [motion.projected(readings[1], flow, k + age) for k in (h - 2, h - 1, h)]
    )
    return lagged.encode(z, np.isfinite(z))


def models(root: Path, year: int) -> list:
    if year == 2025:
        net, _ = forecast.load_models(
            train.folder(root, "pairs-matched"), trio_maps.MATCHED
        )
        return [
            m.eval().to("mps", memory_format=torch.channels_last)
            for m in net["observed-3"]
        ]
    if year not in crossfit.YEARS:
        raise ValueError("Training year required")
    d = root / "unified/train/excluded"
    rec = archive.read(d / "receipt.json", risk_fit.EXCLUDED)
    cfg = archive.read(d / "method.json", rec["method"])
    entry = archive.read(d / f"{year}.json", rec["files"][str(year)])
    if (
        entry["method"] != rec["method"]
        or entry["excluded"] != year
        or year in entry["used"]
        or max(entry["used"]) > 2023
        or cfg["gap"] != 168
        or cfg["program"] != digest(Path(crossfit.__file__))
    ):
        raise ValueError("Wrong excluded-year fit")
    nets = []
    for seed in contrast.SEEDS:
        path = d / f"{year}-{seed}.pt"
        if digest(path) != entry["weights"][path.name]:
            raise ValueError("Wrong checkpoint")
        spec = train.Fit("observed", 3, seed)
        m = network.Storm(spec.heads, spec.source, spec.width)
        m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        nets.append(
            m.requires_grad_(False).eval().to("mps", memory_format=torch.channels_last)
        )
    return nets


def policy(group: str) -> dict:
    return {
        "code": digest(Path(__file__)),
        "models": risk_fit.EXCLUDED if group == "train" else trio_maps.MATCHED,
        "group": group,
        "issue": arrays.INPUTS[group],
        "forecast_radar": arrays.EARLY[group],
        "raw": RADAR[group],
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (lagged, local, motion, forecast, calendar, network)
        },
    }


def home(root: Path, group: str) -> Path:
    if group not in COUNTS:
        raise ValueError("Only 2020–25")
    return root / "unified" / "prior-echo" / ("short-" + group)


def validate(z, t: int, sig: str, s: np.ndarray, h: np.ndarray) -> tuple:
    p, radar = z["prob"], z["projection"]
    if (
        int(z["t"]) != t
        or str(z["method"]) != sig
        or not np.array_equal(s, z["site"])
        or not np.array_equal(h, z["lead"])
        or radar.shape != (len(s), 3, 128, 128)
        or radar.dtype != np.uint8
        or p.shape != (len(s), 32, 32, 6)
        or np.any((h < 4) | (h > 12))
    ):
        raise ValueError("Unaligned early guidance")
    forecast.check(p)
    return p, radar


@torch.inference_mode()
def run(root: Path, group: str) -> None:
    lagged.setup()
    folder = home(root, group)
    folder.mkdir(exist_ok=True, parents=True)
    sig = freeze(folder / "method.json", policy(group))
    launch = arrays.Forecasts(root, group)
    radar = arrays.receipt(root, group, "radar", RADAR[group])
    plans = calendar.proposals()
    count = missing = 0
    year = None
    files = {}
    start = time.monotonic()
    for t in launch.issues:
        items = plans[t]
        ix = [
            i
            for i, x in enumerate(items)
            if 4 <= x.lead <= 12 and instant(t + x.lead).year == instant(t).year
        ]
        if not ix:
            continue
        if year != instant(t).year:
            year = instant(t).year
            nets = {"observed": models(root, year)}
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research reserve")
        key = launch.home / "radar" / f"{t}.npz"
        if digest(key) != radar["files"][str(t)]:
            raise ValueError("Radar history changed")
        with np.load(key, allow_pickle=False) as z:
            sources = z["sources"]
            if (
                int(z["issue"]) != t
                or str(z["method"]) != radar["method"]
                or list(zip(z["site"], z["lead"], strict=True))
                != [(x.radar, x.lead) for x in items]
            ):
                raise ValueError("Wrong early forecast")
        a = launch.get(t)
        s, h = a.sites[ix], a.leads[ix]
        if list(zip(s, h, strict=True)) != [
            (items[i].radar, items[i].lead) for i in ix
        ]:
            raise ValueError("Misordered endpoints")
        p, _ = forecast.execute(nets, arrays.Launch(t, s, h, a.data[ix]), "mps")
        path = folder / f"{t}.npz"
        earlier = np.full((len(ix), 3, 128, 128), lagged.UNKNOWN, "u1")
        for j, i in enumerate(ix):
            if not sources[i]:
                missing += 1
                continue
            src = items[i].sweeps(root)
            if digest(src) != sources[i]:
                raise ValueError("Source substituted")
            d, stamps = local.data_for(src, str(s[j]), t)
            earlier[j] = project(d, stamps, int(h[j]))
        if not path.exists():
            with path.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f, t=t, site=s, lead=h, method=sig, prob=p[:, 0], projection=earlier
                )
            path.with_suffix(".part").replace(path)
        with np.load(path, allow_pickle=False) as z:
            a, b = validate(z, t, sig, s, h)
            if not np.array_equal(p[:, 0], a) or not np.array_equal(earlier, b):
                raise ValueError("Forecast changed")
        files[str(t)] = digest(path)
        count += len(ix)
        if len(files) in (1, 10) or not len(files) % 150:
            LOG.info(
                "Projected %d/%d %.1fs", count, COUNTS[group], time.monotonic() - start
            )
    if count != COUNTS[group]:
        raise ValueError("Incomplete short forecast")
    LOG.info(
        "%s %d cases missing %d, forecast %s",
        group,
        count,
        missing,
        freeze(
            folder / "receipt.json",
            {"method": sig, "files": files, "count": count, "missing": missing},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=COUNTS)
    a = ap.parse_args()
    run(a.root, a.group)
