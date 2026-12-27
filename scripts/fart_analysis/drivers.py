"""Matched r29 drivers and older FART predictions at actual sensor times.

The M5 runs the reference model once per issue. Both test arms see
identical fields, interpolation and historical reports. The earlier
surface forecast verifies at issue time, the earlier air profile at
the last eligible sounding. Never use a verifying report from the future.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.coverage import HORIZON
from pipeline.plains.forecast import Forecaster, interpolate_profiles
from pipeline.plains.observations import BALLOON_LAG, instant
from pipeline.plains.records import History, Window
from scripts.fart_analysis.calendar import YEARS, digest, freeze, issues
from scripts.fart_moisture.bridge import EXT, PIN, bounds
from scripts.fart_moisture.forecasts import GRID_PINS, PINS, Frozen, Inputs

LOG = logging.getLogger(__name__)
HOURS = np.arange(61, dtype=np.int64)
VERSION = 1


def clocks(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if BALLOON_LAG != 2:
        raise ValueError("Different reporting lag")
    last = (t - BALLOON_LAG) // 12 * 12
    return t - 3, last - 2, last


def tail(root: Path, years: list[int]) -> None:
    """Use the same continuation as the publisher near F60 on the affected launches."""
    if HORIZON != 84 or digest(EXT / "manifest.json") != PIN:
        raise ValueError("Use WX_PLAINS_CORE_HOURS=84 and the frozen continuation")
    for k, v in json.loads((EXT / "manifest.json").read_bytes())["files"].items():
        if digest(EXT / k) != v:
            raise ValueError(f"Unexpected file {k}")
    model = Forecaster([EXT / f"member-{m}.pt" for m in (1, 2, 3)])
    folder = root / "bridge"
    folder.mkdir(parents=True, exist_ok=True)
    for year in years:
        ts = np.array([int(t) for t in issues(year) if bounds(int(t))[0] < 60])
        hist = History.load((int(ts[0]) - 72) // 12 * 12, int(ts[-1]))
        for i in range(0, len(ts), 6):
            chunk = ts[i : i + 6]
            if all((folder / f"{h}.npy").exists() for h in chunk):
                continue
            w = hist.inputs(chunk)
            _, a = model.predict(w, np.array([60]))
            curves = interpolate_profiles(w, a)
            for j, t in enumerate(chunk):
                data = curves[j, bounds(int(t))[1]]
                if not np.isfinite(data).all():
                    raise ValueError("Invalid continuation")
                path = folder / f"{t}.npy"
                with path.with_suffix(".part").open("wb") as f:
                    np.save(f, data)
                path.with_suffix(".part").replace(path)
        LOG.info("%s continuation for %d issues", year, len(ts))
        del hist


def archive(root: Path, t: int) -> Path:
    return root / "drivers" / f"{instant(t):%Y}" / f"{t}.npz"


def run(root: Path, years: list[int], device: str, batch: int, limit: int) -> None:
    if HORIZON != 60 or shutil.disk_usage(root).free < 20 * 1024**3:
        raise ValueError("Check core horizon or storage")
    model = Frozen(device)
    # FART predicts in-domain stations first, then the boundary. Undo only
    # for the innovation against obs. The r29 projector needs forecast order.
    observed_order = np.argsort(model.base.ids)
    if not np.array_equal(
        model.base.ids[observed_order], np.arange(len(model.base.ids))
    ):
        raise ValueError("Surface station inventory changed")
    start = time.monotonic()
    freeze(
        root / "drivers.json",
        {
            "version": VERSION,
            "torch": str(torch.__version__),
            "device": device,
            "batch": batch,
            "pins": {k.name: v for k, v in (PINS | GRID_PINS).items()},
            "extension": PIN,
            "forecast_source": digest(
                Path(__file__).parents[1] / "fart_moisture/forecasts.py"
            ),
        },
    )
    for year in years:
        ts = issues(year)
        if limit:
            ts = ts[:limit]
        archive(root, int(ts[0])).parent.mkdir(parents=True, exist_ok=True)
        data = Inputs(int(ts.min() - 16), int(ts.max()))
        # The older sounding prediction is shared by launches that saw the same balloon.
        older = np.unique(clocks(ts)[1])
        prior = {}
        for i in range(0, len(older), batch):
            subset = older[i : i + batch]
            _, _, pred = model.predict(data, subset, np.array([0, 2]))
            a = interpolate_profiles(data.hist.inputs(subset), pred)
            prior.update({k: row[2].copy() for k, row in zip(subset, a, strict=True)})
        for i in range(0, len(ts), batch):
            sel = ts[i : i + batch]
            if all(archive(root, int(t)).exists() for t in sel):
                continue
            surface_issue, air_issue, valid = clocks(sel)
            w = data.hist.inputs(sel)
            if not np.array_equal(w.hours - w.age, valid):
                raise ValueError("Sonde clock")
            old = model.predict(data, surface_issue, np.array([0, 3]))[0][:, 1]
            surface, anchors, air = model.predict(data, sel, HOURS)
            for j, t in enumerate(sel):
                dest = archive(root, int(t))
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f,
                        version=VERSION,
                        t=t,
                        previous=np.array([surface_issue[j], air_issue[j], valid[j]]),
                        obs=w.surface[j, 0],
                        recent=w.upper[j, 0],
                        expected_surface=old[j, observed_order],
                        expected_air=prior[air_issue[j]],
                        surface=surface[j],
                        raw=anchors[j],
                        air=air[j],
                        spread=model.spread[j],
                    )
                dest.with_suffix(".part").replace(dest)
            if i % (batch * 6) == 0 or i + batch >= len(ts):
                LOG.info(
                    "%s %d/%d %s %.1fs",
                    year,
                    i + len(sel),
                    len(ts),
                    device,
                    time.monotonic() - start,
                )
        del data


@dataclass
class Driver:
    issue: int
    obs: np.ndarray
    recent: np.ndarray
    expected_surface: np.ndarray
    expected_air: np.ndarray
    surface: np.ndarray
    raw: np.ndarray
    air: np.ndarray
    spread: np.ndarray

    @classmethod
    def load(cls, root: Path, t: int) -> Driver:
        if HORIZON != 60:
            raise ValueError("Use the core process for interpolation")
        with np.load(archive(root, t), allow_pickle=False) as f:
            if (
                int(f["t"]) != t
                or int(f["version"]) != VERSION
                or not np.array_equal(
                    f["previous"], np.concatenate(clocks(np.array([t])))
                )
            ):
                raise ValueError("Incompatible driver clocks")
            obs, recent = f["obs"], f["recent"]
            w = Window(np.array([t]), obs[None, None], recent[None, None])
            raw, air = [
                interpolate_profiles(w, f[name][None])[0] for name in ("raw", "air")
            ]
            start, end = bounds(t)
            if start < 60:
                last = np.load(root / "bridge" / f"{t}.npy")
                for j in range(start + 1, 61):
                    r = (j - start) / (end - start)
                    air[j] = air[start] * (1 - r) + last * r
            v = cls(
                t,
                obs,
                recent,
                f["expected_surface"],
                f["expected_air"],
                f["surface"],
                raw,
                air,
                f["spread"],
            )
        if not all(
            np.isfinite(x).all()
            for x in (
                v.surface,
                v.raw,
                v.air,
                v.spread,
                v.expected_surface,
                v.expected_air,
            )
        ):
            raise ValueError("Nonfinite FART forecast")
        return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tail", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    if a.tail:
        tail(a.root, a.years)
    else:
        run(a.root, a.years, a.device, a.batch, a.limit)


if __name__ == "__main__":
    main()
