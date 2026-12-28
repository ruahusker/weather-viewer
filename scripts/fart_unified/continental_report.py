"""Audit the private continental engineering replay without verifying weather.

Packed examples are checked against their own 3 km maps. Counts on straight
grid lines are compared with both neighbours at the same scale, pooled by
opportunity. No scoring, training, or live file updates occur here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_run as run

LOG = logging.getLogger(__name__)
WINDOWS = {"middle": tuple(range(16, 36)), "late": tuple(range(36, 61))}


def load(root: Path, pin: str) -> tuple:
    folder = ci.directory(root) / "audit"
    receipt = folder / "receipt.json"
    if digest(receipt) != pin:
        raise ValueError("Unknown national audit")
    item = json.loads(receipt.read_bytes())
    method = folder / "method.json"
    if digest(method) != item["method"] or json.loads(
        method.read_bytes()
    ) != run.design(digest(folder.parent / "issued.json")):
        raise ValueError("The forecast source, environment or method has changed")
    rows = {int(h): d for h, d in item["results"].items()}
    if set(rows) != set(range(run.START, 61)):
        raise ValueError("Incomplete national run")
    return folder, item, rows


def example(folder: Path, method: str, h: int, row: dict, valid: np.ndarray) -> dict:
    if h not in run.EXAMPLE or valid.shape != ci.SIZE or valid.dtype != bool:
        raise ValueError("Unknown example area or time")
    path = folder / f"{h:02d}.npz"
    if digest(path) != row["details"]["example"]:
        raise ValueError("Changed forecast archive")
    result = {}
    with np.load(path, allow_pickle=False) as f:
        if (
            set(f.files) != {"method", "lead", *run.FORECASTS}
            or int(f["lead"]) != h
            or str(f["method"]) != method
        ):
            raise ValueError("Changed example method or lead")
        for k in run.FORECASTS:
            raw = f[k]
            x = np.full(valid.shape, run.draw.gen.CLEAR_DBZ, dtype="f")
            if raw.shape != x[ci.EDGE].shape or raw.dtype != run.grids.TYPE:
                raise ValueError("Unknown packed format")
            x[ci.EDGE] = run.grids.unpack("reflectivity", raw)
            if run.fingerprint(x) != row["maps"][k]["sha"] or not np.isfinite(x).all():
                raise ValueError("Decoded map and timing run disagree")
            ref = result.get("original", x)
            checks = run.draw.serialized(x, ref, valid, h)
            if not np.array_equal(x, checks):
                raise ValueError("Repeated encoding changed a predicted value")
            if (
                k == "half"
                and h < run.draw.revival.START
                and not np.array_equal(x, result["count"])
            ):
                raise ValueError("Premature gap adjustment")
            result[k] = x
    return result


def check_rows(rows: dict) -> None:
    for h in range(12, 61):
        table = rows[h]["maps"]
        base = table["original"]
        if set(table) != set(run.FORECASTS):
            raise ValueError("Unknown forecast comparison")
        for k, item in table.items():
            if h <= 15 and item != base:
                raise ValueError("Changed protected early maps")
            if k == "half" and h < run.draw.revival.START and item != table["count"]:
                raise ValueError("Changed early history")
            for t in ("5", "20", "35", "45"):
                cur = item["frames"][t]
                prev = rows[max(h - 1, 12)]["maps"][k]["frames"][t]
                if (
                    cur["area"] != cur["overlap"] + cur["new"]
                    or prev["area"] != cur["overlap"] + cur["gone"]
                ):
                    raise ValueError("Discontinuous map totals")
                if int(t) >= 35 and cur != base["frames"][t]:
                    raise ValueError("Protected cores changed")
            after = item["frames"]["20"]["area"]
            before = base["frames"]["20"]["area"]
            if (
                after - before != 2 * item["up20"] - item["changed20"]
                or not 0 <= item["up20"] <= item["changed20"]
            ):
                raise ValueError("Changed coverage totals are inconsistent")
        if (h in run.CONTROL) != ("reconstruction20" in rows[h]["details"]):
            raise ValueError("Missing reconstruction control")


def boundary_ratio(counts: np.ndarray) -> dict:
    """Index one measures parity between crossings on and beside grid lines."""
    a = np.asarray(counts, dtype=np.float64)
    if (
        a.shape != (2, 3, 2)
        or not np.all(np.isfinite(a))
        or (a < 0).any()
        or np.any(a[:, :, 0] > a[:, :, 1])
    ):
        raise ValueError("Invalid crossing table")

    def ratio(x: np.ndarray) -> dict:
        yes, all_ = x[1]
        near, possible = x[0] + x[2]
        return {
            "line": [int(yes), int(all_)],
            "adjacent": [int(near), int(possible)],
            "relative": None
            if not (all_ and near and possible)
            else float(yes / all_ / (near / possible)),
        }

    return {
        k: ratio(x) for k, x in zip(("x", "y", "both"), (*a, a.sum(0)), strict=True)
    }


def totals(rows: dict, hours: tuple, key: str) -> dict:
    data = [rows[h]["maps"][key] for h in hours]
    reference = [rows[h]["maps"]["original"] for h in hours]
    out = {k: sum(a[k] for a in data) for k in ("changed20", "up20", "new5")}
    out["down20"] = out["changed20"] - out["up20"]
    out["frames"] = {}
    for t in ("5", "20", "35", "45"):
        d = [r["frames"][t] for r in data]
        reg = {s: sum(x[s] for x in d) for s in ("area", "overlap", "new", "gone")}
        base = sum(r["frames"][t]["area"] for r in reference)
        reg["relative_area"] = reg["area"] / base if base else None
        if int(t) <= 20:
            p = max(range(len(hours)), key=lambda i: max(d[i]["axis"]))
            reg.update(longest=max(d[p]["axis"]), lead=hours[p])
        out["frames"][t] = reg
    out["seam"] = {
        i: boundary_ratio(np.sum([d["seams"][i] for d in data], axis=0))
        for i in ("32", "96", "128")
    }
    return out


def report(root: Path, pin: str) -> str:
    folder, item, rows = load(root, pin)
    check_rows(rows)
    valid = np.zeros(ci.SIZE, bool)
    valid[ci.EDGE] = ci.grid.mask()
    history = {}
    for h in run.EXAMPLE:
        sample = example(folder, item["method"], h, rows[h], valid)
        history[str(h)] = {
            k: int(np.sum((f >= 20) != (sample["count"] >= 20)))
            for k, f in sample.items()
        }
        del sample
    summary = {
        "source": pin,
        "code": digest(Path(__file__)),
        "cells": int(valid.sum()),
        "examples": history,
        "wall": item["wall"],
        "setup": item["launch"],
        "peak_mib": max(v["peak_kib"] for v in rows.values()) / 1024,
    }
    summary["controls"] = {str(h): rows[h]["details"] for h in run.CONTROL}
    # The control hours include two extra passes of the generator.
    # Timings include multiple candidate maps and archive reconstruction.
    normal = [rows[h]["time"] for h in range(16, 61) if h not in run.CONTROL]
    summary["seconds"] = {}
    for key in normal[0]:
        vals = [x[key] for x in normal]
        p50, p90 = np.quantile(vals, [0.5, 0.9])
        summary["seconds"][key] = {
            "p50": float(p50),
            "p90": float(p90),
            "mean": float(np.mean(vals)),
        }
    for name, hours in WINDOWS.items():
        out = {k: totals(rows, hours, k) for k in run.FORECASTS}
        out["generator"] = {
            k: sum(rows[h]["details"][k] for h in hours)
            for k in ("supported", "active", "tiles", "new_support", "new_wet")
        }
        summary[name] = out
    return freeze(folder / "summary.json", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt")
    args = parser.parse_args()
    LOG.info("National engineering report %s", report(args.root, args.receipt))
