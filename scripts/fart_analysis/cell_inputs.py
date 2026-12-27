"""Prepare forecast-only 9 km predictors of 3 km core survival.

No measurement at the verifying hour enters this program. The historical
files hold grids from a single radar, unlike the national mosaic. All regional
pooling is normalized over available forecasts. The test footprint is smaller
than the patch. The forecast is never conditioned on verification coverage.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_data, cell_history, cell_issue, outflow
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import tracked_score

LOG = logging.getLogger(__name__)
HISTORY = {
    "development": "a5619f373c385b634fe62e0268493b4c4fbc72ed05d6e9874640628af9011a48",
    "v1": "0a2c1889ce853939fd113076109712d64dbbc0573a115e2eb74a1466fd4b3f70",
    "check": "203830c7783841c4e24f250d3ec99dbb77e3f2436126b4757fb2f139f0cf588a",
}
HISTORY_METHOD = "af67abbe55352b83b0c2a6b3ddb008957a3f362f46a200787c9b453cf38e6f63"
DEV_AIR = "abccc6f1068d34b0e2ee1d89f731cf0ffc30332d1280810d2a2bb70d7266d5f5"
# Cumulative number of inputs in each comparison.
WIDTHS = {"images": 12, "environment": 32, "history": 59, "dynamics": 64}
CROP = slice(16, 112)
SIDE = 32


def reduce_grid(v: np.ndarray, kind: str = "mean") -> np.ndarray:
    if v.shape[-2:] != (128, 128) or kind not in ("mean", "max"):
        raise ValueError("Expected a FART 128 by 128 patch")
    a = v[..., CROP, CROP].reshape(*v.shape[:-2], SIDE, 3, SIDE, 3)
    return (a.mean if kind == "mean" else a.max)(axis=(-3, -1))


def weather(air: np.ndarray, row: dict, domain: np.ndarray) -> np.ndarray:
    t, d, tw, p, cape, cin, lcl, lifted, moist, u, v, us, vs, th, ce, re, cn, rn = air.T
    # Calculate physical convergence and vapor flux with a smoothed
    # wind and vapor field. Avoid false gradients along the coverage edge.
    x = ce * u + cn * v
    y = re * u + rn * v
    vsx = ce * us + cn * vs
    vsy = re * us + rn * vs
    e = 6.112 * np.exp((17.67 * d) / (d + 243.5))
    q = 622 * e / np.maximum(p - 0.378 * e, 1)
    coverage = outflow.blur(domain.astype("f"), 2.0)

    def smooth(a: np.ndarray) -> np.ndarray:
        return outflow.blur(tracked_score.image(row, a, 0.0), 2.0) / np.maximum(
            coverage, 0.002
        )

    def converge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        rate = -(np.gradient(smooth(a), axis=1) + np.gradient(smooth(b), axis=0)) / 3000
        return np.where(coverage > 0.9, rate, 0)[row["i"], row["j"]]

    return np.array(
        [
            (t - 12) / 16,
            (t - d) / 8,
            (t - tw) / 6,
            (p - 950) / 100,
            np.log1p(cape / 75),
            np.minimum(cin, 0) / 120,
            lcl / 1600,
            lifted / 12,
            moist,
            th * 3,
            x / 9,
            y / 9,
            vsx / 17,
            vsy / 17,
            np.hypot(x - vsx, y - vsy) / 16,
            converge(x, y) * 1e4,
            converge(q * x, q * y) * 1e3,
            q / 10,
            row["pop"].astype("f") * 3,
            np.log1p(np.maximum(row["rate"].astype("f"), 0) * 90),
        ],
        "f",
    )


def validate(row: dict, history: dict) -> None:
    n = len(row["i"])
    if (
        any(
            history[k].item() != row[k].item() for k in ("site", "issue", "lead", "day")
        )
        or not np.array_equal(
            row["i"].astype(int) + int(row["at"][0]) - 64, history["rows"]
        )
        or not np.array_equal(
            row["j"].astype(int) + int(row["at"][1]) - 64, history["cols"]
        )
        or str(history["identity"]) != HISTORY_METHOD
        or history["values"].shape != (n, 27)
        or not 4 <= int(row["lead"]) <= 12
    ):
        raise ValueError("Wrong launch or alignment")


def features(row: dict, history: dict, air: np.ndarray) -> np.ndarray:
    validate(row, history)
    public, prior, base, domain, response = outflow.unpack(row, air)
    coverage = reduce_grid(domain.astype("f"))
    den = coverage.clip(min=1 / 9)
    z = (
        np.maximum(
            np.stack(
                (
                    public,
                    prior,
                    base,
                    tracked_score.image(row, row["low"].astype("f") / 100),
                )
            ),
            0,
        )
        / 30
    )
    # Reproject time and coverage along with dBZ fractions and maxima.
    forecasts = [
        *list(reduce_grid(z) / den),
        *list(reduce_grid(z[:2], "max")),
        *list(reduce_grid((z[:2] >= 20 / 30).astype("f")) / den),
        *list(reduce_grid((z[:2] >= 35 / 30).astype("f")) / den),
        coverage,
        np.where(coverage > 0, (int(row["lead"]) - 8) / 4, 0),
    ]
    raw = weather(air, row, domain)
    aux = tracked_score.image(row, np.vstack((raw, history["values"].T)), 0)
    dynamics = np.stack(
        (
            np.log1p(response.ascent / 2.0),
            np.log1p(response.cooling * 8.0),
            np.hypot(response.east, response.south) * 3,
            response.instability * 3,
            np.tanh(response.ascent / 4.0) * response.instability * 5,
        )
    )
    value = np.vstack(
        (
            np.stack(forecasts),
            reduce_grid(aux) / den,
            reduce_grid(dynamics * domain) / den,
        )
    )
    if value.shape != (WIDTHS["dynamics"], SIDE, SIDE) or not np.isfinite(value).all():
        raise ValueError("Unstable physical inputs")
    return value.clip(-6, 6).astype("f2")


def work(root: Path, part: str) -> Path:
    return (root if part == "development" else root / "cell-test") / "early"


def roster(root: Path, part: str, pred: str, air: str) -> list:
    base = work(root, part)
    source = base / part / "sharpen-2574/receipt.json"
    fields = base / "columns" / part / "receipt.json"
    past = root / "histories" / part / "receipt.json"
    history = past.parents[1] / "method.json"
    if (
        digest(source) != pred
        or digest(fields) != air
        or digest(past) != HISTORY[part]
        or digest(history) != HISTORY_METHOD
        or read(history)["code"] != digest(Path(cell_history.__file__))
        or read(past)["code"] != HISTORY_METHOD
        or read(fields)["method"] != digest(fields.parents[1] / "method.json")
    ):
        raise ValueError("Unexpected input archive")
    a, b, c = (read(f)["files"] for f in (source, fields, past))
    if a.keys() != b.keys() or a.keys() != c.keys() or not a:
        raise ValueError("Missing forecast inputs")
    return [(root, part, k, a[k], b[k], c[k]) for k in sorted(a)]


def case(job: tuple) -> tuple:
    root, part, key, src, weather, obs = job
    base = work(root, part)
    row = cell_issue.load(base / part / "sharpen-2574" / key, src)
    history = cell_issue.load(root / "histories" / part / key, obs)
    air = cell_issue.load(base / "columns" / part / key, weather)
    if str(air["source"]) != src:
        raise ValueError("Mismatched columns")
    return (
        key,
        int(row["issue"]),
        int(row["lead"]),
        str(row["site"]),
        features(row, history, air["fields"]),
    )


def run(root: Path, part: str, pred: str, air: str, workers: int) -> None:
    jobs = roster(root, part, pred, air)
    dest = root / "patches" / part
    dest.mkdir(exist_ok=True, parents=True)
    pin = freeze(
        dest / "method.json",
        {
            "source": pred,
            "columns": air,
            "history": HISTORY[part],
            "code": {
                m.__name__: digest(Path(m.__file__))
                for m in (cell_history, cell_data, cell_issue, outflow, tracked_score)
            },
            "predictors": digest(Path(__file__)),
            "groups": WIDTHS,
        },
    )
    out = dest / "inputs.npz"
    if out.exists():
        if digest(out) != read(dest / "receipt.json")["inputs"]:
            raise ValueError("Stale inputs")
        return
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, r in enumerate(pool.map(case, jobs, chunksize=5), 1):
            rows.append(r)
            if i % 400 == 0:
                LOG.info("%s %d/%d %.1fs", part, i, len(jobs), time.monotonic() - start)
    with out.with_suffix(".part").open("wb") as f:
        np.savez(
            f,
            **{
                k: np.stack(v)
                for k, v in zip(
                    ("key", "issue", "lead", "site", "x"),
                    zip(*rows, strict=True),
                    strict=True,
                )
            },
            method=pin,
        )
    out.with_suffix(".part").replace(out)
    LOG.info(
        "%s %d %s",
        part,
        len(rows),
        freeze(dest / "receipt.json", {"method": pin, "inputs": digest(out)}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=HISTORY)
    p.add_argument("--forecast", default=cell_data.FORECASTS["development"])
    p.add_argument("--columns", default=DEV_AIR)
    p.add_argument("--workers", type=int, default=7, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.part, a.forecast, a.columns, a.workers)
