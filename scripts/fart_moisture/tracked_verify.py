"""Score the predeclared forecasts against radar, grouped by valid week."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import metrics
from scripts.fart_moisture import tracked_lock as lock
from scripts.fart_moisture import tracked_score as study
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.placement import compute

LOG = logging.getLogger(__name__)
DECISION = Path(__file__).resolve().parents[2] / "docs/fart-short-lock-20261227.json"
PIN = "3bb87a214df7c3d65387b68ed6a6217667901921484decda4d61f4dc7d3b2db6"


def evaluate(root: Path, pins: dict, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    methods = (*study.CONTROLS, *lock.arms())
    cohorts = lock.check(DECISION, PIN)
    rows = []
    for name, design in cohorts.items():
        path = root / name
        sealed = path / "chosen.json"
        if (
            sha(sealed) != design["forecasts"]
            or sha(path / f"sharpen-{lock.SEED}/receipt.json") != design["inputs"]
        ):
            raise ValueError("Different forecasts from the preregistration")
        decisions = json.loads(sealed.read_bytes())
        for row, measured in study.pairs(path, lock.SEED, pins[name]):
            forecasts, sig = lock.prediction(row)
            key = f"{row['day']}-{row['site']}.npz"
            if decisions.pop(key) != sig:
                raise ValueError("Prediction differs from locked output")
            result = study.evaluate(row, measured, forecasts, True, True)
            h = int(row["lead"])
            rows.append(
                {
                    "sample": name,
                    "site": str(row["site"]),
                    "day": int(row["day"]),
                    "valid": int(row["issue"]) + h,
                    "lead": h,
                    **result,
                }
            )
        if decisions:
            raise ValueError("Missing test observations")
        LOG.info("%s complete, %d rows", name, len(rows))
    archive(
        dest,
        methods=methods,
        meta=json.dumps(
            {"decision": PIN, "labels": pins, "code": sha(Path(__file__))},
            sort_keys=True,
        ),
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    )
    LOG.info("Matched %d rows %s", len(rows), sha(dest))


def describe(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        h = z["lead"]
        valid = z["valid"]
        sample = z["sample"]
        comp = z["scores"]
        low = z["low"]
        place = z["placement"][:, -1]
        methods = list(z["methods"])
    if (
        meta["decision"] != PIN
        or methods != [*study.CONTROLS, *lock.arms()]
        or len(h) != sum(a[1] for a in lock.FORECASTS.values())
    ):
        raise ValueError("Missing results")
    result = {
        "sha256": sha(path),
        "decision": meta["decision"],
        "labels": meta["labels"],
        "methods": methods,
    }
    month = (
        (valid * 3600).astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12
    ) + 1
    primary = (h >= 4) & (h <= 9)
    groups = {
        "primary": primary,
        "all": h > 0,
        "weak": (h >= 4) & (h <= 11),
        **{name: primary & (sample == name) for name in lock.FORECASTS},
        **{f"F{i:02d}": h == i for i in range(4, 13)},
        **{
            name: primary & np.isin(month, mo)
            for name, mo in [
                ("winter", [12, 1, 2]),
                ("spring", [3, 4, 5]),
                ("summer", [6, 7, 8]),
                ("fall", [9, 10, 11]),
            ]
        },
    }
    for k, ix in groups.items():
        common = place[ix].sum(0)[0]
        section = {
            "cases": int(ix.sum()),
            "hours": len(set(valid[ix])),
            "equal_area_20": {
                "pixels": int(common[0]),
                "hits": common[1:3].astype(int).tolist(),
                "fss33": compute(common).tolist(),
            },
        }
        result[k] = section
        for layer, items in (("composite", comp), ("km", low)):
            out = section[layer] = {}
            a = items[ix]
            sums = a.sum(0)
            centers = metrics.scores(sums)
            detailed = k in ("primary", "all", "weak")
            if detailed:
                _, draws = metrics.paired(a[:, [0, -1]], valid[ix])
            for i, th in enumerate(metrics.LEVELS):
                group = out[str(int(th))] = {}
                for j, m in enumerate(methods):
                    if not detailed and j not in (0, len(methods) - 1):
                        continue
                    values = metrics.values(centers[j, i])
                    group[m] = {
                        **{s: values[s] for s in metrics.SCORES[:7]},
                        "cells": sums[j, i, :4].astype(int).tolist(),
                    }
                if detailed:
                    group["paired95"] = {
                        s: metrics.interval(draws[:, 1, i, j] - draws[:, 0, i, j])
                        for j, s in enumerate(metrics.SCORES[:7])
                    }
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--v2a", required=True)
    p.add_argument("--v2b", required=True)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    pins = {"v2a": a.v2a, "v2b": a.v2b}
    if not a.summary:
        evaluate(a.folder, pins, a.dest)
    output = describe(a.dest)
    if output["labels"] != pins:
        raise ValueError("Mismatched summary")
    lock.write(a.dest.with_suffix(".json"), output)
