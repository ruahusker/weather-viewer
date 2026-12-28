"""Check both numerical deliveries before joining any daily verifying amount."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import daily_control as control
from scripts.fart_astra import daily_extract as ex
from scripts.fart_astra import daily_plan
from scripts.fart_astra import runner as r
from scripts.fart_astra import station_compare as stations

LOG = logging.getLogger(__name__)
MAX_HOURLY_MM = 0.001
MAX_STATION_SUM_MM = 0.01


def cases(task: dict) -> list[str]:
    return sorted(k for k, v in task["issues"].items() if v["n"])


def water_check(a: np.ndarray, b: np.ndarray) -> dict:
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[0] != 60
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Unpaired station check")
    diff = np.abs(a.astype("d") - b)
    worst = float(diff.max())
    total = float(diff.sum(0).max())
    if worst > MAX_HOURLY_MM or total > MAX_STATION_SUM_MM:
        raise ValueError(f"Hourly or accumulated amount changed {worst:g}, {total:g}")
    return {
        "n": a.size,
        "mean_mm": float(diff.mean()),
        "max_mm": worst,
        "max_station_sum_mm": total,
    }


def values(home: Path, proof: dict, task: dict, key: str) -> np.ndarray:
    arrays = []
    for name in ("r29a", *ex.MODES):
        folder = home / ("control" if name == "r29a" else "sample/" + name)
        path = folder / f"{key}.npy"
        if f.hash_file(path) != proof[name]:
            raise ValueError("Forecast checksum changed")
        x = np.load(path, allow_pickle=False)
        if (
            x.shape != (task["issues"][key]["n"], 3)
            or not np.isfinite(x).all()
            or x.min() < 0
        ):
            raise ValueError("Invalid daily amount")
        arrays.append(x)
    return np.stack(arrays)


def run(j: Path, plan: str, ref: str, comp: str) -> str:
    home, task, spec = daily_plan.load(j, plan)
    cfg = f.check(home / "control/all.json", ref)
    sample = f.check(home / "sample/all.json", comp)
    keys = cases(task)
    if any(q["spec"] != plan or sorted(q["records"]) != keys for q in (cfg, sample)):
        raise ValueError("Wrong archive or launch order")
    profiles = r.read(j / "storm/reserve/stations-receipt.json", stations.DRIVERS)
    y, x = np.unravel_index(spec["station_pixels"], r.SHAPE)
    points = control.points.SiteGrid(
        control.points.Weights(), {"rows": y.tolist(), "cols": x.tolist()}
    )
    records = {}
    code = control.source()
    if control.DRIVERS != stations.DRIVERS:
        raise ValueError("Reference has different drivers")
    for key in keys:
        taskrow = task["issues"][key]
        saved = f.check(home / "control" / (key + ".json"), cfg["records"][key])
        if (
            saved["spec"] != plan
            or saved["issue"] != key
            or saved["inputs"] != control.DRIVERS
            or saved["code"] != code
            or saved["n"] != taskrow["n"]
        ):
            raise ValueError("Reference provenance mismatch")
        row = {"r29a": saved["file"]}
        for name in ex.MODES:
            item = f.check(
                home / "sample" / name / (key + ".json"), sample["records"][key][name]
            )
            if (
                item["mode"] != name
                or item["issue"] != key
                or item["spec"] != plan
                or item["verified"] != 85
                or item["receipt"] != taskrow[name]
                or item["fields"] != list(ex.FIELDS)
                or item["n"] != taskrow["n"]
            ):
                raise ValueError("Unverified Astra run")
            row[name] = item["file"]
        values(home, row, task, key)
        path = home / "control" / f"asos-{key}.npy"
        if f.hash_file(path) != saved["asos"]:
            raise ValueError("Wrong station sample")
        trial = np.load(path, allow_pickle=False)
        _, guide = stations.guide(j, int(key), profiles["files"][key], points)
        row["crosscheck"] = water_check(guide[:, 5], trial)
        records[key] = row
        LOG.info("%s %s", key, row["crosscheck"])
    return f.record(
        home / "delivery.json",
        {
            "plan": plan,
            "control": ref,
            "sample": comp,
            "records": records,
            "code": code,
            "audit": f.hash_file(Path(__file__)),
            "stations": f.hash_file(Path(stations.__file__)),
            "hourly_mm": MAX_HOURLY_MM,
            "station_sum_mm": MAX_STATION_SUM_MM,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("plan")
    p.add_argument("ref")
    p.add_argument("comp")
    LOG.info("Matched deliveries %s", run(**vars(p.parse_args())))
