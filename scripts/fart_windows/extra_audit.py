"""Reconstruct M5 forecasts and independently count errors on Vibe."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import coherence, cooling, fit, minimum, verify
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import replay_metrics as rm

LOG = logging.getLogger(__name__)
RAINFALL = "dd4ba432edbb567b8161d662e54842da959249a8fa8a138e68a18d0905d9637a"
THERMAL = "01b14996f26f24bd6ed65f4f16c959b8e47eddcdd84c68131464cc7a3f8fef44"


def reproduce(root: Path, z: dict, m: dict) -> tuple:
    d = nd.folder(root, "separate")
    t = nd.folder(root, "training")
    fit_temp = f.check(t / "fit.json", minimum.FIT)
    fit_low = f.check(t / "low-fit.json", obs.LOW_FIT)
    again = minimum.curves(z, m, fit_low)
    maxerr = {}
    with np.load(d / "low.npz", allow_pickle=False) as a:
        for key, b in again.items():
            maxerr[key] = float(np.max(abs(b - a[key])))
    x = z["fields"]
    coordinates = cooling.coords(m, z)
    with np.load(d / "cool.npz", allow_pickle=False) as a:
        saved = dict(a)
    for i, h in enumerate(z["issues"]):
        grid, k = cooling.predictors(x[i : i + 1], np.array([h]), *coordinates)
        for key, change in (
            ("candidate", grid[0] @ np.array(fit_temp["beta"])),
            ("shift", fit_temp["mean"]),
        ):
            y = cooling.apply(
                x[i, 0].astype("d"), x[i, 1].astype("d"), change, k[0]
            ).astype("f")
            maxerr[key] = max(maxerr.get(key, 0), float(np.max(abs(y - saved[key][i]))))
    if max(maxerr.values()) > 2.0e-5:
        raise ValueError("Temperature reconstruction mismatch")
    return again, saved, maxerr


def issuance(root: Path, hourly: np.ndarray, raw: np.ndarray) -> tuple:
    rule = f.check(nd.ex.home(root) / "issued.json", verify.ISSUE)
    h = hourly.astype("d")
    three = []
    six = []
    for t in range(0, 60, 3):
        x = h[:, t : t + 3]
        weight = rule["weights"]["3"][
            "1-12" if t < 12 else "13-36" if t < 36 else "37-60"
        ]["weight"]
        p = x.max(1) * (1 - weight) + weight * (1 - (1.0 - x).prod(1))
        three.append(p)
        if t % 6 == 0:
            v = hourly[:, t : t + 6]
            six.append(np.minimum(v.sum(1), np.maximum(v.max(1), raw[:, t + 5])))
    a, s, _ = coherence.project(h, np.stack(three, 1), np.stack(six, 1))
    return a, s


def check_rain(pred: np.ndarray, wet: np.ndarray, report: dict, w: int) -> int:
    total = 0
    for a, b in ((0, 12), (12, 36), (36, 60), (12, 60)):
        acc = 0.0
        count = 0
        events = 0
        for h in range(a, b, w):
            part = wet[:, h + 1 : h + w + 1]
            ok = np.isfinite(wet[:, 0]) & np.isfinite(part).all(1)
            truth = (part == 1).any(1)
            guess = pred[:, h // w]
            acc += np.square(guess[ok] - truth[ok]).sum()
            count += int(ok.sum())
            events += int(truth[ok].sum())
        r = report[str(w)][fit.key(a, b)]["scores"]
        if (
            count != r["n"]
            or events != r["wet"]
            or abs(acc / count - r["arms"]["forecast"]["brier"]) > 1.0e-10
        ):
            raise ValueError("Precipitation recount")
        if a != 12 or b != 60:
            total += count
    return total


def check_low(
    raw: np.ndarray, low: dict, cold: dict, x: np.ndarray, ix: slice, report: dict
) -> int:
    total = 0
    for j, a in enumerate((0, 24), 1):
        g = np.s_[:, a : a + 24]
        y = raw[:, 24:][:, a : a + 24].min(1).astype("d")
        ok = np.isfinite(y)
        methods = {
            "fart": x[g].min(1),
            "shift": cold["shift"][g][:, :, ix].min(1),
            "estimate": cold["candidate"][g][:, :, ix].min(1),
            "fixed": low[f"fixed{j}"][:, ix, 7],
            "vary": low[f"vary{j}"][:, ix, 7],
        }
        table = report["low"][fit.key(a, a + 24)]["all"]
        if table["n"] != ok.sum():
            raise ValueError("Changed temperature sample")
        for key, p in methods.items():
            error = np.abs(p[ok] - y[ok]).mean()
            if abs(table["results"][key]["mean"]["value"] - error) > 1.0e-6:
                raise ValueError("Low error changed")
        total += int(ok.sum())
    return total


def run(root: Path) -> str:
    d = nd.folder(root, "separate")
    m, z, o, _ = rm.values(root)
    rain = f.check(d / "rain.json", RAINFALL)
    temp = f.check(d / "thermals.json", THERMAL)
    if any(r["observations"] != rm.LABELS for r in (rain, temp)):
        raise ValueError("Different tests")
    low, cold, err = reproduce(root, z, m)
    x = z["fields"]
    a, s = issuance(root, x[:, 5], x[:, 6])
    result = {}
    for name, ix in rm.NETWORKS.items():
        wet = o["wet"][:, :, ix]
        table = rain["networks"][name]["windows"]
        result[name] = {
            "checked_3": check_rain(a[:, :, ix], wet, table, 3),
            "checked_6": check_rain(s[:, :, ix], wet, table, 6),
            "checked_low": check_low(
                o["temp"][:, :, ix],
                low,
                cold,
                x[:, 0, :, ix],
                ix,
                temp["networks"][name],
            ),
        }
    return f.record(
        d / "audit.json",
        {
            "thermal": THERMAL,
            "wet": RAINFALL,
            "max_forecast_diff": err,
            "verification": result,
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Audit %s", run(p.parse_args().root))
