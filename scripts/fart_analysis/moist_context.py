"""Evaluate nearby echoes with stricter reference forecasts and support tests.

Use a time and place control learned on other dates, alone and with r29
reflectivity. Compare two new atmospheric forecasts trained on the same
dates with the same inputs for calendar and location. Keep separate control
for the existing early FART probability guidance. One validation split is
a whole set of launch days, including repeated weather in different issues.
"""

from __future__ import annotations

import argparse
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_analysis import ingredients
from scripts.fart_analysis import moist_learn as learn
from scripts.fart_analysis import moist_nearby as nearby
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
BASE = "fbc49f3ee6aac20a8afcb2b14c5c0f497cde28408b72dccab0be08b87f69443a"
MODES = ("time_place", "time_place_map", "atmosphere", "with_probabilities")
TRIALS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@lru_cache(maxsize=140)
def positions(site: str) -> tuple:
    i, j = center(site)
    dy, dx = np.indices((25, 25), dtype="f") - 12
    y = grid.TOP - (i + 5 * dy + 0.5) * grid.SPACING
    x = grid.LEFT + (j + 5 * dx + 0.5) * grid.SPACING
    return grid.transform().transform(x, y, direction="INVERSE")


def coordinates(site: str, valid: int, lead: int) -> np.ndarray:
    lon, lat = positions(site)
    theta = 2 * np.pi * (valid / 24 + lon / 360)
    a = valid * 2 * np.pi / (365.2425 * 24)
    y = (lat - 39) / 10
    x = (lon + 96) / 20
    constant = np.ones_like(y)
    return np.stack(
        [
            x,
            y,
            x * y,
            x * x,
            y * y,
            np.sin(theta),
            np.cos(theta),
            np.sin(a) * constant,
            np.cos(a) * constant,
            np.sin(2 * a) * constant,
            np.cos(2 * a) * constant,
            (lead - 36) / 24 * constant,
        ],
        axis=-1,
    ).astype("f2")


def predictors(
    x: np.ndarray, r: np.ndarray, coords: np.ndarray, mode: str
) -> np.ndarray:
    if (
        mode not in MODES
        or x.shape[:-1] != r.shape[:-1]
        or coords.shape != (*x.shape[:-1], 12)
    ):
        raise ValueError("Bad features")
    z = np.zeros_like(x)
    if mode == "time_place_map":
        z[..., :10] = r[..., :10]
    elif mode in ("atmosphere", "with_probabilities"):
        z[..., : learn.N_BASE] = x[..., : learn.N_BASE]
        z[..., 19] = 0
        if mode == "atmosphere":
            z[..., 12:17] = 0
    z[..., learn.N_BASE :] = coords
    return z


def unique(
    site: np.ndarray, valid: np.ndarray, lead: np.ndarray, allowed: np.ndarray
) -> np.ndarray:
    """Keep the longest lead issued for each station and validating instant in a band."""
    if not len(site) == len(valid) == len(lead) == len(allowed):
        raise ValueError("Broken schedule")
    ids = np.flatnonzero(allowed)
    ix = ids[np.argsort(-lead[ids], kind="stable")]
    result = {}
    for i in ix:
        result.setdefault((site[i], int(valid[i])), i)
    selected = np.zeros(len(site), bool)
    selected[list(result.values())] = True
    return selected


def summarize(a: dict, p: np.ndarray) -> dict:
    y = a["y"]
    w = y[..., 2]
    if (
        p.shape != (*w.shape, len(MODES), 2)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise ValueError("Missing forecasts")
    eligible = w.sum((1, 2), dtype="d")
    wet = (y[..., :2] * w[..., None]).sum((1, 2), dtype="d")
    estimate = (p * w[..., None, None]).sum((1, 2), dtype="d")
    loss = ((p - y[..., None, :2]) ** 2 * w[..., None, None]).sum((1, 2), dtype="d")
    diff = estimate - wet[:, None, :]
    regional = diff**2 / np.maximum(eligible, 1)[:, None, None]
    local = loss - regional
    if local.min() < -1e-4:
        raise ValueError("Negative residual loss")
    draws = np.random.default_rng(782).multinomial(24, [1 / 24] * 24, 8000)
    geo = np.array([ANTENNAS[str(s)][0] for s in a["site"]])
    out = {}
    for label, band in (("F13-35", a["lead"] < 36), ("F36-60", a["lead"] >= 36)):
        valid = band & (eligible > 0)
        once = unique(a["site"], a["valid"], a["lead"], valid)
        cuts = {
            "all": valid,
            "once": once,
            "west": once & (geo < -105),
            "central": once & (geo >= -105) & (geo < -90),
            "east": once & (geo >= -90),
            "cool": once & np.isin(a["group"] // 2, [0, 1, 2, 9, 10, 11]),
            "warm": once & np.isin(a["group"] // 2, [3, 4, 5, 6, 7, 8]),
        }
        if label == "F36-60":
            cuts.update(
                {"F36-47": once & (a["lead"] < 48), "F48-60": once & (a["lead"] >= 48)}
            )
        table = {}
        for name, ids in cuts.items():
            g = np.eye(24)[a["group"][ids]].T
            n = g @ eligible[ids]
            if not np.any(n):
                raise ValueError("No verified weather")
            record = {
                "maps": int(ids.sum()),
                "dates": int(np.count_nonzero(n)),
                "centers": int(n.sum()),
                "event_rate": (wet[ids].sum(0) / n.sum()).tolist(),
                "forecast": (estimate[ids].sum(0) / n.sum()).tolist(),
            }
            denom = draws @ n
            safe = denom > 0
            for kind, err in (
                ("brier", loss),
                ("map_mean", regional),
                ("within_map", local),
            ):
                sums = np.einsum("di,ijk->djk", g, err[ids])
                point = sums.sum(0) / n.sum()
                trials = (
                    np.einsum("rd,djk->rjk", draws[safe], sums)
                    / denom[safe, None, None]
                )
                record[kind] = {"mean": point.tolist()}
                for i, j in TRIALS:
                    if name not in ("all", "once") and (
                        kind != "brier" or (i, j) != (1, 3)
                    ):
                        continue
                    ci = np.quantile(
                        trials[:, j] - trials[:, i], [0.025, 0.975], axis=0
                    )
                    change = point[j] - point[i]
                    key = MODES[j] + " minus " + MODES[i]
                    record[kind][key] = np.stack(
                        [change, *ci, ((sums[:, j] - sums[:, i]) < 0).sum(0)], axis=-1
                    ).tolist()
            table[name] = record
        out[label] = table
    return out


def run(root: Path, device: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder = root / "moist/context"
    folder.mkdir(exist_ok=True)
    original = folder.parent / "nearby"
    if (
        digest(original / "report.json") != BASE
        or digest(original / "method.json")
        != ingredients.read(original / "report.json")["method"]
        or ingredients.read(original / "method.json")["code"]
        != digest(Path(nearby.__file__))
    ):
        raise ValueError("Changed target")
    a = learn.prepare(root, "plume30")
    a["pin"] = freeze(
        folder / "method.json",
        {
            "input": a["pin"],
            "reference": BASE,
            "code": digest(Path(__file__)),
            "base": digest(Path(learn.__file__)),
            "modes": MODES,
            "labels": nearby.CUTS,
            "comparisons": [
                "Brier difference",
                "low 95%",
                "high 95%",
                "improved dates",
            ],
            "bootstrap": "8,000 paired draws on 24 launch dates in 2025",
            "once": "Longest available lead in each band per radar and valid hour",
            "groups": "Longitude of radar, 105 and 90 W. Warm uses April to September.",
        },
    )
    r = nearby.prepare(root, a)
    coords = np.stack(
        [
            coordinates(str(s), int(v), int(h))
            for s, v, h in zip(a["site"], a["valid"], a["lead"], strict=True)
        ]
    )
    preds = []
    for mode in MODES:
        x = predictors(a["x"], r, coords, mode)
        preds.append(learn.predict({**a, "x": x}, mode, device, folder))
        del x
    p = np.stack(preds, axis=-2)
    path = folder / "forecast.npz"
    if not path.exists():
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, p=p, **{k: v for k, v in a.items() if k not in ("x", "y")})
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["pin"]) != a["pin"] or not np.allclose(saved["p"], p, atol=2e-6):
            raise ValueError("Forecast changed")
        p = saved["p"]
    results = summarize(a, p)
    for key, report in results.items():
        LOG.info("%s one per sweep %s", key, report["once"]["brier"]["mean"])
    LOG.info(
        "Completed %s",
        freeze(
            folder / "report.json",
            {
                "method": a["pin"],
                "forecast": digest(path),
                "results": results,
                "weights": {w.name: digest(w) for w in folder.glob("*.pt")},
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = parser.parse_args()
    run(args.root, args.device)
