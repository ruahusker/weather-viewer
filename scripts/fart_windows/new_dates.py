"""Generate station forecasts without opening any new confirming observations."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

from pipeline.plains import products
from scripts.fart_agent import files as f
from scripts.fart_analysis.calendar import issues
from scripts.fart_moisture import points
from scripts.fart_windows import extract as ex
from scripts.fart_windows import gauges, instruments

LOG = logging.getLogger(__name__)
FIELDS = ("temp", "dew", "speed", "sky", "spread", "wet", "six_raw")
CHOICE = (0, 1, 4, 7, 9, 10, 17)
CASES = {"training": 2025, "separate": 2026}
ASOS = 655
CRN = 132


def calendar(root: Path, group: str) -> np.ndarray:
    if group not in CASES:
        raise ValueError("Unexpected year group")
    ts = issues(CASES[group])
    if group == "training":
        if len(ts) != 144:
            raise ValueError("Changed development schedule")
        return ts
    used = ex.dates(2026, ex.sites(root))
    selected = ts[(np.abs(ts[:, None] - used) > 84).all(1)]
    if len(selected) != 164 or np.unique(selected // 24).size != 34:
        raise ValueError("Changed comparison schedule")
    return selected


def folder(root: Path, group: str) -> Path:
    if group not in CASES:
        raise ValueError("Unrecognized windows")
    return ex.home(root) / "extra" / group


def read(root: Path, group: str, pin: str) -> tuple:
    d = folder(root, group)
    m = f.check(d / "forecasts.json", pin)
    p = d / "forecasts.npz"
    if (
        m["code"] != f.hash_file(Path(__file__))
        or m["group"] != group
        or m["data"] != f.hash_file(p)
        or tuple(m["fields"]) != FIELDS
    ):
        raise ValueError("Forecast audit failed")
    with np.load(p, allow_pickle=False) as a:
        z = dict(a)
    dates = calendar(root, group)
    sites = ex.sites(root)
    if (
        not np.array_equal(z["issues"], dates)
        or not np.array_equal(z["ids"], sites["station_ids"])
        or z["fields"].shape != (len(dates), len(FIELDS), 60, ASOS + len(m["external"]))
        or not np.isfinite(z["fields"]).all()
    ):
        raise ValueError("Changed grid or times")
    return m, z


def fields(root: Path, t: int, grid: points.SiteGrid) -> tuple:
    d = ex.drivers.Driver.load(root, t)
    ctx = grid.begin(d.obs[None], t, ex.drivers.HOURS, d.surface, d.raw, d.air)
    result = []
    for h in range(1, 61):
        _, _, (x, _, _) = grid.prepare(
            ctx, t, h, d.surface[h], d.raw[h], d.air[h], True
        )
        result.append(x[:, CHOICE].T.copy())
    y = np.stack(result, axis=1).astype("f")
    if not np.isfinite(y).all() or np.any((y[5:] < 0) | (y[5:] > 1)):
        raise ValueError("Incomplete station forecast")
    return y, d.obs


def six(x: np.ndarray) -> np.ndarray:
    # The raw six-hour chance stored on a forecast row ends at that hour.
    hours = np.lib.stride_tricks.sliding_window_view(x[:, 5], 6, axis=1)
    return products.union_probability(x[:, 6, 5:], hours, axis=-1)


def run(root: Path, group: str) -> str:
    d = folder(root, group)
    d.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(d).free < 1024**3:
        raise ValueError("Insufficient scratch space")
    f.check(root / "drivers.json", ex.DRIVERS)
    roster = ex.sites(root)
    previous = f.check(ex.home(root) / "2025/forecasts.json", gauges.LABEL_PINS[2025])
    if previous["grid"] != f.hash_file(Path(points.__file__)) or previous[
        "source"
    ] != f.hash_file(Path(ex.__file__)):
        raise ValueError("Forecast code changed")
    ref = gauges.forecasts(root, 2025) if group == "training" else None
    loc = instruments.inventory() if group == "separate" else []
    if group == "separate" and len(loc) != CRN:
        raise ValueError("Different independent roster")
    ids = np.asarray(roster["station_ids"])
    row, col = np.unravel_index(roster["station_pixels"], ex.SHAPE)
    grid = points.SiteGrid(
        points.Weights(),
        {
            "rows": row.tolist() + [s["row"] for s in loc],
            "cols": col.tolist() + [s["col"] for s in loc],
        },
    )
    ts = calendar(root, group)
    saved = np.empty((len(ts), len(FIELDS), 60, len(ids) + len(loc)), dtype="f")
    start = np.empty((len(ts), len(ids), 2), dtype="f")
    records = {}
    for i, time in enumerate(ts):
        t = int(time)
        path = ex.drivers.archive(root, t)
        bridge = root / "bridge" / f"{t}.npy"
        info = {
            "driver": f.hash_file(path),
            "bridge": f.hash_file(bridge) if bridge.is_file() else None,
        }
        if ref is not None and previous["clocks"][str(t)] != info:
            raise ValueError("Different development driver")
        saved[i], obs = fields(root, t, grid)
        start[i] = obs[ids][:, [0, 8]]
        if info["driver"] != f.hash_file(path):
            raise ValueError("Forecast changed during calculation")
        records[str(t)] = info
        if (i + 1) % 10 == 0 or i == 0:
            LOG.info("%s %d/%d", group, i + 1, len(ts))
    difference = None
    if ref is not None:
        np.testing.assert_array_equal(ts, ref["issues"])
        np.testing.assert_array_equal(start[:, :, 1], ref["launch"])
        np.testing.assert_array_equal(saved[:, 5], ref["prob"])
        difference = float(np.max(np.abs(six(saved) - ref["six"])))
        if difference > 2.0e-7:
            raise ValueError("Six-hour probabilities changed")
    sig = f.arrays(
        d / "forecasts.npz", {"fields": saved, "start": start, "issues": ts, "ids": ids}
    )
    return f.record(
        d / "forecasts.json",
        {
            "fields": FIELDS,
            "group": group,
            "issues": ts.tolist(),
            "days": int(np.unique(ts // 24).size),
            "data": sig,
            "drivers": ex.DRIVERS,
            "roster": ex.ROSTER,
            "external": loc,
            "max_six_diff": difference,
            "files": records,
            "code": f.hash_file(Path(__file__)),
            "grid": previous["grid"],
            "driver_reader": f.hash_file(Path(ex.drivers.__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=tuple(CASES))
    LOG.info("Station forecasts %s", run(**vars(p.parse_args())))
