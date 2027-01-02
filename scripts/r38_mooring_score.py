"""Matched station forecast test of pressure evolution and the pressure gradient.

These scores compare the station networks before spatial interpolation.
Live-map errors need separate evaluation. The January 08 UTC replay is
a diagnostic, the 2025 launches are development data. Never read 2026.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import pacific_cyclone as cyc
from pipeline.plains import pacific_mooring as bu
from pipeline.plains import pacific_obs as ocean
from scripts.r37_pacific_replay import load_array
from scripts.r38_mooring_train import read
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
STAMP = "2027010108"


def sensors(pairs: dict) -> np.ndarray:
    return np.concatenate([pairs[k] for k, n, s in bu.EXTRA], -1).astype("f")


def evaluate(pred: np.ndarray, target: np.ndarray, cold: np.ndarray) -> dict:
    """Count each pair of stations once at a common valid hour."""
    if pred.shape[1:] != target.shape:
        raise ValueError("Unpaired marine comparison")

    def mean(a: np.ndarray) -> dict:
        ok = np.isfinite(a).all(0)
        if not ok.any():
            return {"n": 0}
        e = a[:, ok]
        return {
            "n": int(ok.sum()),
            "absolute": np.abs(e).mean(1, dtype=float).round(5).tolist(),
            "bias": e.mean(1, dtype=float).round(5).tolist(),
        }

    residual = pred - target
    pressure = residual[..., 0]
    vector = np.linalg.norm(residual[..., 1:], axis=-1)
    distance = np.linalg.norm(bu.distance(), axis=-1)
    i, j = np.where(np.triu((distance > 0) & (distance < 300)))
    gradient = pressure[:, :, i, :] - pressure[:, :, j, :]
    low = np.where(cold[None, :, :, None], pressure, np.nan)
    return {
        "pressure": mean(pressure),
        "low": mean(low),
        "wind": mean(vector),
        "contrast": mean(gradient),
    }


def old_and_new(
    history: np.ndarray, pack: dict, hours: np.ndarray, ref: Path, net: bu.Graph
) -> np.ndarray:
    history = history.copy()
    history[:, :, bu.HOLD] = np.nan
    if len(hours) == 0 or len(history) != len(hours):
        raise ValueError("Unpaired station histories")
    original = history[:, [bu.LAGS.index(k) for k in cyc.LAGS]]
    raw = cyc.features(original, sensors(pack), hours)
    base, _ = cyc.infer(ref, raw, history[:, 0])
    x = bu.prepare(history, hours, bu.remote_sensing(hours, pack))
    with torch.inference_mode():
        new = torch.cat([net(q) for q in torch.from_numpy(x).split(128)]).numpy()
    new = np.where(np.isfinite(base), new, np.nan)
    return np.stack([base, new])


def year(root: Path, old: Path, net: bu.Graph) -> dict:
    _, targets, hours, hist = read(root, 2025, 12)
    with np.load(root / "marine-track/sensors-2025.npz") as a:
        sensors = {}
        for k, _, _ in bu.EXTRA:
            t = a[k + "_times"]
            j = np.searchsorted(t, hours)
            if not np.array_equal(t[j], hours):
                raise ValueError("Issue clocks disagree")
            sensors[k] = a[k][j].astype("f")
            sensors[k + "_times"] = hours
    pred = old_and_new(hist, sensors, hours, old / "cyclone-low.pt", net)
    cold = hist[:, 0, :, 0] < 1005
    return {
        k: evaluate(pred[:, :, :, s], targets[:, :, s], cold)
        for k, s in [
            ("total", slice(0, 18)),
            ("middle", slice(3, 12)),
            ("late", slice(12, 18)),
        ]
    }


def january_inputs(old: Path) -> tuple[np.ndarray, dict]:
    issue = issue_hour(STAMP)
    hist = bu.report_history(issue, np.load(old / "reports30.npy"))
    with np.load(old / "raw8.npz") as a:
        active = [
            load_array(old, "goes_flow_v1", issue),
            load_array(old, "goes_v2", issue),
            a["atms"],
        ]
    data = {}
    for value, (key, _, _) in zip(active, bu.EXTRA, strict=True):
        data[key] = cyc.sensor_features(value[None], key)
        data[key + "_times"] = np.array([issue])
    return hist, data


def january(root: Path, old: Path, net: bu.Graph, last: int) -> dict:
    history, pack = january_inputs(old)
    pred = old_and_new(
        history, pack, np.array([issue_hour(STAMP)]), old / "cyclone-low.pt", net
    )
    target = np.full_like(pred[0], np.nan)
    base = root / "evaluation" / f"ndbc-{last:02}"
    data = json.loads((base / "report.json").read_text())
    ids = list(ocean.SITES)
    for rec in data:
        target[0, ids.index(rec["site"]), rec["hour"] - 1, 0] = rec["observed"]
    import pandas as pd

    for i, key in enumerate(ids):
        file = base / f"{key}.csv"
        if not file.is_file():
            continue
        rows = pd.read_csv(file, index_col=0, parse_dates=[0])
        for t, q in rows.iterrows():
            h = int(t.timestamp()) // 3600 - issue_hour(STAMP)
            if 1 <= h <= last:
                target[0, i, h - 1] = q[["PRES", "u", "v"]].values
    out = evaluate(pred, target, history[:, 0, :, 0] < 1005)
    result = {}
    california = np.array([31 <= lat < 38 for lat, _ in ocean.SITES.values()])
    out["california"] = evaluate(
        pred,
        np.where(california[None, :, None, None], target, np.nan),
        history[:, 0, :, 0] < 1005,
    )
    for i, key in enumerate(ids):
        seq = np.stack([target[0, i, :, 0], *pred[:, 0, i, :, 0]])
        if np.isfinite(seq).any():
            result[key] = [
                [round(float(x), 3) if np.isfinite(x) else None for x in row]
                for row in seq
            ]
    out["stations"] = result
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("name")
    p.add_argument("--last", type=int, default=13, choices=range(1, 19))
    opts = p.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    folder = opts.root / "work" / opts.name
    net = bu.load(folder / "graph.pt")
    a = year(opts.root, opts.old, net)
    b = january(opts.root, opts.old, net, opts.last)
    report = {"arms": ["r37 station network", opts.name], "dev": a, "jan": b}
    (folder / f"stations-{opts.last:02}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    LOG.info("Development %s", a["total"])
    LOG.info("California %s", b["california"])
    LOG.info(
        "46054 measured r37 and new at F07 %s", [k[6] for k in b["stations"]["46054"]]
    )


if __name__ == "__main__":
    main()
