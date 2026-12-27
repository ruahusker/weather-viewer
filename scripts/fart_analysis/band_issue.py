"""Issue the observation-based rain bands without any radar or model products.

The only forecast weights used here are FART's band learners. The input
columns are raw station reports and delayed mandatory balloon observations.
The 2026 evaluation calendar is preselected and independent of weather.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.records import History, Window
from scripts.fart_analysis import band_data as data
from scripts.fart_analysis import band_net as net
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_moisture import archive, samples
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.environment import TILE, axes

LOG = logging.getLogger(__name__)


def schedule(root: Path, year: int) -> np.ndarray:
    if year == 2026:
        return issues(2026)
    if year != 2025:
        raise ValueError("Only post-training weather")
    v = root.parent / "v1"
    if digest(v / "main.json") != samples.PLAN_HASH["main"]:
        raise ValueError("Development dates changed")
    extra = [q["issue"] for q in archive.cases(v, "main", year)]
    return np.union1d(issues(2025), extra)


def features(w: Window, grid: data.Project) -> np.ndarray:
    n = len(w.hours)
    s, a = data.clocks(w.hours)
    if (
        not np.array_equal(s, w.hours[:, None] - data.records.LAGS[[0, 2, 3, 4]])
        or not np.array_equal(w.hours[:, None] - a, w.age[:, None] + [0, 12])
        or (w.age < 2).any()
    ):
        raise ValueError("Incompatible release lag")
    low = w.surface[:, [0, 2, 3, 4]].reshape(n * 4, -1, 16)
    high = w.upper[:, :2].reshape(n * 2, -1, 8, 5)
    x = grid.surface(low).reshape(n, 4, *data.SHAPE, -1)
    y = grid.upper(high).reshape(n, 2, *data.SHAPE, -1)
    v = net.join(x, y, w.hours)
    if not np.isfinite(v).all():
        raise ValueError("Invalid observation grid")
    return v


def remap(p: np.ndarray, at: tuple[int, int], subset: tuple = SUBSET) -> np.ndarray:
    if p.shape != (*data.SHAPE, data.YCOUNT):
        raise ValueError("Incorrect band geometry")
    r, c = axes(at, TILE, 1)
    y = (r[subset].astype("f") - data.OFFSET[0]) / data.SIZE
    x = (c[subset].astype("f") - data.OFFSET[1]) / data.SIZE
    return cv2.remap(
        p.astype("f"), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def hour(p: np.ndarray, h: int) -> np.ndarray:
    """Time-centered probabilities. Hold the last centered estimate to F60."""
    if p.shape != (net.M, *data.SHAPE, data.YCOUNT) or not 1 <= h <= 60:
        raise ValueError("Forecast outside band range")
    t = min(max(0.0, (h - 2) / 3), net.M - 1)
    i = int(t)
    return (1.0 - t + i) * p[i].astype("f") + (t - i) * p[min(i + 1, net.M - 1)].astype(
        "f"
    )


def folder(root: Path, year: int, seeds: tuple | list) -> Path:
    return root / "band" / ("issue-" + "-".join(map(str, seeds))) / str(year)


def run(root: Path, year: int, seeds: list, device: str) -> None:
    begin = time.monotonic()
    table = data.Project()
    nets, hashes = zip(*(net.load(root, s, device) for s in seeds), strict=True)
    t = schedule(root, year)
    out = folder(root, year, seeds)
    out.mkdir(parents=True, exist_ok=True)
    key = freeze(
        out / "method.json",
        {
            "issues": t.tolist(),
            "models": hashes,
            "seeds": seeds,
            "device": device,
            "code": digest(Path(__file__)),
        },
    )
    files = {}
    for i in range(0, len(t), 24):
        ts = t[i : i + 24]
        if not all((out / f"{h}.npz").exists() for h in ts):
            hist = History.load(int(ts.min() - 48), int(ts.max()))
            w = hist.inputs(ts)
            x = features(w, table)
            prob = net.forecast(nets, x, device)
            for j, h in enumerate(ts):
                dest = out / f"{h}.npz"
                if dest.exists():
                    continue
                if not np.isfinite(prob[j]).all():
                    raise ValueError("Bad rain-band prediction")
                src, flights = data.clocks(np.array([h]))
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f,
                        method=key,
                        issue=h,
                        surface=src[0],
                        air=flights[0],
                        bands=prob[j].astype("f2"),
                    )
                dest.with_suffix(".part").replace(dest)
        for h in ts:
            path = out / f"{h}.npz"
            with np.load(path, allow_pickle=False) as f:
                if str(f["method"]) != key or int(f["issue"]) != h:
                    raise ValueError("Launch time changed")
            files[str(h)] = digest(path)
        if i % 240 == 0 or len(files) == len(t):
            LOG.info(
                "Year %d %d/%d %.2fs",
                year,
                len(files),
                len(t),
                time.monotonic() - begin,
            )
    LOG.info(
        "Band forecast %s",
        freeze(out / "receipt.json", {"method": key, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", nargs="+", type=int, choices=(2025, 2026), required=True)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=net.SEEDS, default=list(net.SEEDS)
    )
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for y in a.years:
        run(a.root, y, a.seeds, a.device)
