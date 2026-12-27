"""Freeze report-time inputs and reconstruct FART launches for a live radar check.

This is a retrospective launch. Reports may be finalized after their original
issue time. Use only observations stamped through the same observation cutoff
as production. A separate 84 hour process supplies the pressure join.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pipeline.plains import arctic, buoys, live
from pipeline.plains.coverage import HORIZON
from pipeline.plains.forecast import Forecaster, interpolate_profiles
from pipeline.plains.observations import BALLOON_LAG, instant
from pipeline.plains.records import LAGS, UPPER_LAGS, Window
from scripts.fart_moisture.bridge import EXT, PIN, bounds
from scripts.fart_moisture.forecasts import Frozen, sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
ISSUES = ("2026122511", "2026122523", "2026122611")


def init_hour(stamp: str) -> int:
    return int(
        datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp() // 3600
    )


def sources(folder: Path, stamp: str) -> None:
    t = init_hour(stamp)
    if instant(t) >= datetime.now(UTC):
        raise ValueError("This replay needs an earlier launch")
    station = folder / "inputs.npz"
    if station.exists():
        return
    w, meta = live.collect(t, refresh=False)
    cycle = (t - BALLOON_LAG) // 12 * 12
    paths = [live.obs_path("surface", t - int(lag)) for lag in LAGS]
    paths.extend(live.obs_path("balloons", cycle - 12 * int(i)) for i in UPPER_LAGS)
    files = {str(p.relative_to(live.LIVE)): sha(p) for p in paths}
    # These are the same reporting-time selections used by the core networks.
    marine, stations = buoys.recent(t)
    ar, balloon, extra = arctic.recent(t)
    if marine.shape[0] != buoys.SPAN or ar.shape[0] != arctic.SPAN:
        raise ValueError("Incomplete launch history")
    record = {
        "stamp": stamp,
        "surface": meta,
        "arctic": extra,
        "ndbc": stations,
        "balloon": instant(cycle).isoformat(),
        "buoy_through": instant(t - 1).isoformat(),
        "observations": files,
        "saved": datetime.now(UTC).isoformat(),
    }
    archive(
        station,
        hours=w.hours,
        surface=w.surface,
        upper=w.upper,
        marine=marine,
        ar=ar,
        balloon=balloon,
        meta=json.dumps(record, allow_nan=False),
    )
    LOG.info(
        "Frozen %s %s ASOS %s balloons %d buoys %s Arctic %s",
        stamp,
        meta["surface"],
        meta["balloons"],
        len(stations),
        extra["surface_live"],
        sha(station),
    )


def station_forecast(folder: Path, stamp: str, model: Frozen) -> None:
    dest = folder / "station.npz"
    if dest.exists():
        return
    src = folder / "inputs.npz"
    with np.load(src, allow_pickle=False) as f:
        t = init_hour(stamp)
        w = Window(f["hours"], f["surface"], f["upper"])
        info = json.loads(str(f["meta"]))
        if w.hours.tolist() != [t] or info["stamp"] != stamp:
            raise ValueError("Wrong observation window")
        with (
            patch.object(buoys, "recent", return_value=(f["marine"], info["ndbc"])),
            patch.object(
                arctic, "recent", return_value=(f["ar"], f["balloon"], info["arctic"])
            ),
        ):
            surface, anchors = model.base.predict(w)
            field, orig, stats = model.core.blend(w, surface, anchors, t, refresh=True)
            air = model.companion.predict(w, orig, model.upper)
    archive(
        dest,
        init=t,
        source=sha(src),
        surface=field[0],
        anchors=interpolate_profiles(w, orig)[0],
        profiles=interpolate_profiles(w, air)[0],
        meta=json.dumps(stats, allow_nan=False),
    )
    LOG.info("Core forecasts %s %s", stamp, sha(dest))


def extension(folder: Path, stamp: str, model: Forecaster) -> None:
    dest = folder / "bridge.npz"
    if dest.exists():
        return
    src = folder / "inputs.npz"
    with np.load(src, allow_pickle=False) as f:
        t = init_hour(stamp)
        w = Window(f["hours"], f["surface"], f["upper"])
        _, anchors = model.predict(w, np.array([60]))
        air = interpolate_profiles(w, anchors)[0]
        left, right = bounds(t)
    archive(dest, source=sha(src), left=left, right=right, profile=air[right])
    LOG.info("Profile bridge %s F%d...F%d %s", stamp, left, right, sha(dest))


def restore(folder: Path, stamp: str) -> tuple:
    src = folder / "inputs.npz"
    with (
        np.load(src, allow_pickle=False) as w,
        np.load(folder / "station.npz") as f,
        np.load(folder / "bridge.npz") as b,
    ):
        t = init_hour(stamp)
        if (
            int(f["init"]) != t
            or str(f["source"]) != sha(src)
            or str(b["source"]) != sha(src)
        ):
            raise ValueError("Wrong observation inputs")
        profile = f["profiles"]
        left, right = bounds(t)
        if (int(b["left"]), int(b["right"])) != (left, right):
            raise ValueError("Wrong extension")
        for h in range(left + 1, 61):
            weight = (h - left) / (right - left)
            profile[h] = profile[left] * (1.0 - weight) + weight * b["profile"]
        return t, w["surface"][:, 0], f["surface"], f["anchors"], profile


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=["inputs", "station", "bridge"])
    p.add_argument("--stamps", nargs="+", default=ISSUES)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.stage == "station":
        if HORIZON != 60:
            raise ValueError("Use the original 60 hour model")
        core = Frozen("cpu")
    if a.stage == "bridge":
        if HORIZON != 84 or sha(EXT / "manifest.json") != PIN:
            raise ValueError("Use the 84 hour extension process")
        for name, digest in json.loads((EXT / "manifest.json").read_bytes())[
            "files"
        ].items():
            if sha(EXT / name) != digest:
                raise ValueError("Extension was modified")
        extended = Forecaster([EXT / f"member-{i}.pt" for i in (1, 2, 3)])
    for stamp in a.stamps:
        folder = a.out / stamp
        folder.mkdir(exist_ok=True, parents=True)
        if a.stage == "inputs":
            sources(folder, stamp)
        elif a.stage == "station":
            station_forecast(folder, stamp, core)
        else:
            extension(folder, stamp, extended)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
