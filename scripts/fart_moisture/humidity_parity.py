"""Replay the fixed blind ATMS trials using only the deployable predictor."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.plains import atms_adjust as adjust
from pipeline.plains import extended_grid, humidity500, profiles
from pipeline.plains.archive import catalog
from pipeline.plains.grids import Reader
from pipeline.plains.observations import instant
from pipeline.plains.products import rh
from pipeline.plains.records import coordinates
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.humidity_pilot import station_profiles
from scripts.fart_moisture.orbit_weather import sites

LOG = logging.getLogger(__name__)
LEVEL = humidity500.K


def identical(a: np.ndarray, b: np.ndarray, tag: str) -> None:
    if not np.array_equal(a, b):
        raise ValueError(
            f"Unexpected {tag} with maximum difference {np.max(abs(a - b)):.6g}"
        )


def replay(folder: Path) -> int:
    """Test every anchor, projected dew point and RH against three delays."""
    lock = Path(__file__).resolve().parents[2] / "docs/fart-humidity-lock-20261227.json"
    if sha(lock) != adjust.LOCK:
        raise ValueError("Unknown verification")
    plan = json.loads(lock.read_bytes())
    model = adjust.Regression.load(folder / "choice/atms.npz")
    with np.load(folder / "weather.npz", allow_pickle=False) as w:
        issue = w["issue"]
        lead = w["lead"][:, 0]
        air = w["air"][:, 0]
        pos = np.asarray(json.loads(str(w["sites"]))["coordinates"])
        projection = csr_matrix(
            (w["coefficients"], w["indices"], w["indptr"]), shape=(77, 88)
        )
        ground = w["ground"][:, 0].reshape(-1, 6)
        before = w["projection"][:, 0].reshape(-1, 8, 5)
    logged = 0
    for lag in (20, 60, 120):
        path = folder / f"choice/forecast-{lag}.npz"
        if plan["predictions"][str(lag)] != sha(path):
            raise ValueError("Different issued forecasts")
        with (
            np.load(folder / f"observed-plus{lag}.npz", allow_pickle=False) as s,
            np.load(path, allow_pickle=False) as f,
        ):
            k = list(s["methods"]).index("p700")
            obs = s["observed"][:, 0, k]
            delta = model.delta(air, pos, issue, lead, obs)
            identical(delta, f["delta"][..., 1], "anchor")
            shift = (projection @ delta.T).T.ravel()
            result = before.copy()
            humidity500.apply(ground, result, shift)
            dew = result[:, LEVEL, 1].reshape(-1, 77)
            identical(dew, f["dew"][..., 2], "projected dew point")
            identical(
                rh(result[:, LEVEL, 0].reshape(-1, 77), dew),
                f["rh"][..., 2],
                "projected RH",
            )
            logged += delta.size
            LOG.info(
                "Delay %d minutes reproduced %d anchors and %d projected columns",
                lag,
                delta.size,
                dew.size,
            )
    return logged


def shadow(root: Path, stamp: str) -> dict:
    """Make a private point-reader copy of the supplemented hourly issue."""
    base = root / "issued"
    if not (base / stamp).is_dir():
        base = root / "pilot-early" / "issued"
    rd = Reader(base, stamp)
    live = root / "humidity/live"
    anchor = np.load(rd.folder / "aloft.npy", allow_pickle=False)
    with np.load(live / (stamp + ".npz"), allow_pickle=False) as saved:
        init = instant(int(saved["issue"]))
        if init.strftime("%Y%m%d%H") != stamp or str(saved["weather"]) != sha(
            rd.folder / "aloft.npy"
        ):
            raise ValueError("Unexpected issue time or weather")
        corr, info = adjust.predict(
            root / "humidity/choice",
            Path("data/observations/atms"),
            init,
            anchor,
            coordinates(catalog()["balloons"]),
        )
        if info["pass_files"] != json.loads(str(saved["receipt"])):
            raise ValueError("Local receipts changed")
        delta = corr.delta if corr is not None else np.zeros(88, "f")
        identical(delta, saved["delta"][info["lead"] - 1, :, 1], "issue increments")
    balloon = sites()
    indices = extended_grid.indices()[balloon["rows"], balloon["cols"]]
    g, base_upper, _ = station_profiles(rd, indices)
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / stamp
        out.mkdir()
        for name in [
            "anchors.f32",
            "aloft.npy",
            "projection.npy",
            "velocity.npy",
            "velocity_gain.npy",
        ]:
            original = rd.folder / name
            if original.is_file():
                os.link(original, out / name)
        cal = profiles._calibration(rd.folder, rd.horizon)
        if humidity500.KEY in cal.info:
            raise ValueError("The forecast already has an adjustment")
        if corr is not None:
            cal = replace(cal, info={**cal.info, humidity500.KEY: corr.pack()})
        cal.save(out / "layers.npz")
        index = json.loads((rd.folder / "index.json").read_bytes())
        index["profile_components"]["layers.npz"] = (out / "layers.npz").stat().st_size
        (out / "index.json").write_text(json.dumps(index))
        copy = Reader(Path(tmp), stamp)
        ground, upper, weights = station_profiles(copy, indices)
        identical(ground, g, "station surface")
        for j, idx in enumerate(indices[::7]):
            for start, stop in [(0, 1), (3, 9), (14, 18), (17, 18)]:
                _, u, _ = profiles.pressure_anchors(copy, int(idx), start, stop)
                # Compare the same batch size. Existing layer calibration has
                # float32 round-off between a point and a multi-hour query.
                g0, expected, _ = profiles.pressure_anchors(rd, int(idx), start, stop)
                if corr is not None:
                    shift = corr.point(weights[7 * j], start, stop)
                    humidity500.apply(g0, expected, shift)
                identical(u, expected, "individual hours")
        dew = upper[..., LEVEL, 1]
        humidity = rh(upper[..., LEVEL, 0], dew)
        with np.load(live / "curve" / (stamp + ".npz"), allow_pickle=False) as f:
            identical(dew, f["dew"][..., 2], "operational temperature")
            identical(humidity, f["humidity"][..., 2], "operational RH")
        change = dew - base_upper[..., LEVEL, 1]
        upper[..., LEVEL, 1] = base_upper[..., LEVEL, 1]
        identical(upper, base_upper, "unrelated pressure fields")
    return {
        "stamp": stamp,
        "anchors": info["anchors"],
        "changed": int(np.count_nonzero(change)),
        "peak": float(abs(change).max()),
        "hourly": float(abs(np.diff(change, axis=0)).max()),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamps", nargs="+")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    results = {
        "replayed": replay(args.root / "humidity"),
        "actual": [],
        "code": sha(Path(__file__)),
    }
    for key in args.stamps:
        stats = shadow(args.root, key)
        LOG.info("Point check %s", stats)
        results["actual"].append(stats)
    if args.save:
        with args.save.open("x") as f:
            json.dump(results, f, sort_keys=True, allow_nan=False, indent=2)
