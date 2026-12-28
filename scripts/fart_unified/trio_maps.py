"""Issue matched 2025 timing forecasts only from the frozen input trajectories."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import PINS, SHARP
from scripts.fart_storm import archive, cases, product, reference, weather
from scripts.fart_unified import (
    arrays,
    choices,
    daily,
    forecast,
    native_draw,
    network,
    train,
    trio,
    trio_driver,
    trio_weather,
)

LOG = logging.getLogger(__name__)
MATCHED = "427c860019a8e2302280c3b5e63bf819fa99c0776babda7c4dc3a8c88d154250"


class Inputs:
    def __init__(self, root: Path, pin: str) -> None:
        self.rows = trio.read(root, trio_driver.PLAN)
        self.folder = root / "unified" / "triplets" / "weather"
        self.rec = archive.read(self.folder / "receipt.json", pin)
        spec = archive.read(self.folder / "method.json", self.rec["method"])
        if (
            spec["code"] != digest(Path(trio_weather.__file__))
            or spec["plan"] != trio_driver.PLAN
            or spec["radar"] != trio_weather.RADAR
            or spec["original"] != arrays.INPUTS["development"]
            or set(map(int, self.rec["files"])) != set(self.rows)
            or self.rec["frames"] != 8505
        ):
            raise ValueError("Changing triplet inputs")

    def load(self, t: int, weather_needed: bool = True) -> tuple:
        fp = self.folder / f"{t}.npz"
        if digest(fp) != self.rec["files"][str(t)]:
            raise ValueError("Weather changed")
        with np.load(fp, allow_pickle=False) as z:
            s, h = z["site"], z["lead"]
            if (
                str(z["method"]) != self.rec["method"]
                or int(z["issue"]) != t
                or list(zip(s, h, strict=True)) != self.rows[t]
            ):
                raise ValueError("Wrong issue or site")
            n = len(h) * 3
            a = arrays.Launch(
                t,
                np.repeat(s, 3),
                np.repeat(h, 3) + np.tile(np.arange(3), len(h)),
                z["features"],
            )
            mask = np.repeat(z["mask"], 3, axis=0)
            if not weather_needed:
                return a, mask
            return (
                a,
                mask,
                z["weather"].reshape(n, 128, 128, 14),
                z["noise"].reshape(n, 128, 128),
            )


def model(root: Path, trial: str, pin: str) -> tuple:
    nets, meta = forecast.load_models(train.folder(root, trial), pin)
    if (
        digest(Path(gen.__file__)) != weather.GEN
        or digest(SHARP / "manifest.json") != PINS[SHARP]
        or (trial == "pairs-matched" and pin != MATCHED)
    ):
        raise ValueError("Wrong model version")
    selected = nets["observed-3"]
    if len(selected) != 3:
        raise ValueError("Need three seeds")
    for net in selected:
        net.to("mps", memory_format=torch.channels_last)
    return {"observed-3": selected}, meta["radar"][0] == "initial"


def allowed(x: arrays.Launch, early: bool) -> arrays.Launch:
    if not np.all((x.leads >= 13) & (x.leads <= 60)):
        raise ValueError("Wrong lead")
    if not early:
        return x
    v = x.data.copy()
    v[..., network.SKY :] = 0
    return arrays.Launch(x.t, x.sites, x.leads, v)


def covered(w: np.ndarray, t: int, h: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            reference.context(a.astype("f"), t, int(k))[0][1][0] <= 0
            for a, k in zip(w, h, strict=True)
        ]
    )


def validate(z, t: int, method: str, pairs: list) -> choices.Pair:
    if (
        str(z["method"]) != method
        or int(z["issue"]) != t
        or list(zip(z["site"], z["lead"], strict=True))
        != [(s, h + j) for s, h in pairs for j in range(3)]
    ):
        raise ValueError("Changed case metadata")
    item = choices.Pair(
        t, z["site"], z["lead"], z["base"], z["fixed"], z["mask"], z["p"]
    )
    item.validate(item.m)
    forecast.check(item.p)
    if np.any(item.b[z["dry"]] >= 5):
        raise ValueError("Unmatched support")
    return item


def difference(x: choices.Pair, previous: choices.Pair) -> tuple:
    if x.t != previous.t:
        raise ValueError("Same launch required")
    lookup = {
        (s, h): i for i, (s, h) in enumerate(zip(previous.s, previous.h, strict=True))
    }
    ids = [lookup[s, h] for s, h in zip(x.s[2::3], x.h[2::3], strict=True)]
    diff = np.abs(x.p[2::3].astype("f") - previous.p[ids].astype("f"))
    if not np.array_equal(x.mask[2::3], previous.mask[ids]):
        raise ValueError("Changed geometry")
    return int(np.count_nonzero(diff)), float(diff.max())


def run(root: Path, trial: str, pin: str, weights: str) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model_group, early = model(root, trial, weights)
    net = replay.Generator("mps")
    driver = Inputs(root, pin)
    previous = (
        choices.Daily(root, "development", daily.GENERIC)
        if trial == "pairs-matched"
        else None
    )
    out = train.folder(root, trial) / "triplets"
    out.mkdir(exist_ok=True)
    method = freeze(
        out / "method.json",
        {
            "code": digest(Path(__file__)),
            "trial": trial,
            "plan": trio_driver.PLAN,
            "reference": cases.REF,
            "weights": weights,
            "weather": pin,
            "short_only": early,
            "control": weather.GEN,
            "source": {
                m.__name__: digest(Path(m.__file__))
                for m in (native_draw, reference, forecast)
            },
            "check": daily.GENERIC if previous else None,
        },
    )
    files = {}
    delta = 0
    peak = 0.0
    frames = 0
    start = time.monotonic()
    for j, t in enumerate(sorted(driver.rows), 1):
        dest = out / f"{t}.npz"
        if not dest.exists():
            if shutil.disk_usage(root).free < 25 * 2**30:
                raise RuntimeError("Storage limit")
            launch, mask, w, noise = driver.load(t)
            x = allowed(launch, early)
            p, _ = forecast.execute(model_group, x, "mps")
            dry = covered(w, t, x.leads)
            b, m = native_draw.draw(
                net, t, x.leads, w, noise, mask, p[:, 0].astype("f"), x.data
            )
            product.protect(
                m.reshape(-1, 3, 128, 128),
                b.reshape(-1, 3, 128, 128),
                mask[::3],
                x.leads[::3],
            )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    issue=t,
                    method=method,
                    site=x.sites,
                    lead=x.leads,
                    base=b,
                    fixed=m,
                    dry=dry,
                    mask=mask,
                    p=p[:, 0],
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            item = validate(z, t, method, driver.rows[t])
        if previous:
            count, size = difference(item, previous.get(t))
            delta += count
            peak = max(peak, size)
            if peak > 0.001:
                raise ValueError(f"Unmatched probability endpoint {peak}")
        frames += len(item.h)
        files[str(t)] = digest(dest)
        if j in (1, 10, len(driver.rows)) or j % 50 == 0:
            LOG.info(
                "%s %d/%d %d maps max endpoint diff %g %.1fs",
                trial,
                j,
                len(driver.rows),
                frames,
                peak,
                time.monotonic() - start,
            )
    LOG.info(
        "Maps %s",
        freeze(
            out / "receipt.json",
            {
                "method": method,
                "files": files,
                "count": frames,
                "endpoint_differences": delta,
                "peak": peak,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("--weather", required=True)
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    run(a.root, a.trial, a.weather, a.weights)
