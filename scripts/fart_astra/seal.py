"""Verify the M5 deliveries and lock all forecast hashes before scoring.

This module never reads verification observations or reference forecasts.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.fart_astra import archive, operator, schedule
from scripts.fart_astra import runner as r

LOG = logging.getLogger(__name__)
MODES = ("auto", "operator")


def ensure_arrays(path: Path, sig: str) -> tuple:
    if r.sha(path) != sig:
        raise ValueError("Unrecognized sample")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"windows", "stations"}:
            raise ValueError("Wrong forecast extract")
        x, zs = z["windows"], z["stations"]
    if (
        x.dtype != np.float32
        or zs.dtype != np.float32
        or x.shape != (336, 128, 128)
        or zs.shape != (85, len(r.KEYS), r.SITES)
        or not np.isfinite(zs).all()
        or np.isinf(x).any()
    ):
        raise ValueError("Bad extract shape or values")
    return x, zs


def check_counts(row: dict) -> None:
    counts = np.asarray(row["counts"])
    if (
        counts.shape != (85, 4)
        or counts.dtype.kind != "i"
        or counts.min() < 0
        or counts.max() > r.ACTIVE
        or np.any(np.diff(counts, axis=1) > 0)
    ):
        raise ValueError("Non-nested coverage")
    values = row["all_fields_blake2b128"]
    if (
        len(values) != 85
        or len(set(values)) != 85
        or not all(re.fullmatch("[0-9a-f]{32}", v) for v in values)
    ):
        raise ValueError("Incomplete numerical run")
    if (
        row["hours"] != 85
        or row["active"] != r.ACTIVE
        or row["fields"] != r.KEYS
        or not 0 < row["solver_s"] <= row["seconds"]
        or not 0 <= row["graphics_s"] <= row["seconds"] - row["solver_s"]
    ):
        raise ValueError("Incomplete forecast")


def seal(
    root: Path, spec: str, auto: str, operator_result: str, choices: str, briefing: str
) -> str:
    plan = r.read(root / f"{spec}.json", spec)
    keys = tuple(str(i) for i in archive.CALENDAR)
    if (
        tuple(sorted(plan["issues"])) != keys
        or plan["program"] != r.SEAL
        or plan["runner"] != r.sha(Path(r.__file__))
        or plan["folder"] != "cases"
        or plan["plan"] != schedule.PLAN
        or plan["catalog"] != schedule.CATALOG
    ):
        raise ValueError("Wrong archive study")
    markers = {"brief": briefing, "auto": auto, "operator": operator_result}
    issued = {}
    for mode, sig in markers.items():
        rec = r.read(root / "results" / mode / "cases.json", sig)
        if (
            rec["schedule"] != spec
            or rec["mode"] != mode
            or rec["decisions"] != (choices if mode == "operator" else None)
            or tuple(sorted(rec["records"])) != keys
        ):
            raise ValueError("Unpaired delivery")
        issued[mode] = rec["records"]
    records = r.read(root / f"{choices}.json", choices)
    if (
        records["spec"] != spec
        or records["brief"] != briefing
        or tuple(sorted(records["decisions"])) != keys
    ):
        raise ValueError("Decision table mismatch")
    program = r.engine(root)
    stats = {}
    for key in keys:
        task = plan["issues"][key]
        t = int(key)
        name = r.stamp(t)
        folder = root / "cases" / name
        receipt = r.read(folder / "receipt.json", task["receipt"])
        if receipt["stamp"] != name or receipt["packet"] != r.sha(
            folder / "weather.npz"
        ):
            raise ValueError("Weather mismatch")
        sig = records["decisions"][key]
        call = r.read(folder / "decision.json", sig)
        if (
            call["issue"] != t
            or call["model"] != operator.MODEL
            or call["effort"] != operator.EFFORT
            or call["program"] != r.SEAL
            or call["receipt"] != task["receipt"]
            or call["briefing"] != issued["brief"][key]
            or call["operator"] != r.sha(Path(operator.__file__))
        ):
            raise ValueError("Wrong decision or missing provenance")
        zones = program.validate(call["decision"])
        item = {
            "decision": sig,
            "zones": len(zones),
            "inference": call["seconds"],
            "usage": call["usage"],
        }
        start = {}
        for mode in markers:
            p = root / "results" / mode / name
            proof = r.read(p / "record.json", issued[mode][key])
            if (
                proof["spec"] != spec
                or proof["issue"] != t
                or proof["program"] != r.SEAL
                or proof["runner"] != plan["runner"]
                or proof["mode"] != mode
                or proof["receipt"] != task["receipt"]
                or proof["choice"] != (sig if mode == "operator" else None)
            ):
                raise ValueError("Different inputs or code")
            required = (
                {"brief.txt", "weather.png"}
                if mode == "brief"
                else {"sample.npz", *(f"F{h:02d}.png" for h in task["maps"])}
            )
            if set(proof["files"]) != required:
                raise ValueError("Missing outputs")
            for n, expected in proof["files"].items():
                if r.sha(p / n) != expected:
                    raise ValueError("Changed output")
                if n.endswith(".png"):
                    with Image.open(p / n) as im:
                        im.verify()
            item[mode] = {"receipt": issued[mode][key], "seconds": proof["seconds"]}
            if mode == "brief":
                continue
            check_counts(proof)
            fields = proof["all_fields_blake2b128"]
            sample = proof["files"]["sample.npz"]
            _, stations = ensure_arrays(p / "sample.npz", sample)
            if mode == "auto":
                start = {
                    "hourly": fields,
                    "stations": stations[0].copy(),
                    "counts": proof["counts"][0],
                }
            elif (
                fields[0] != start["hourly"][0]
                or not np.array_equal(stations[0], start["stations"])
                or proof["counts"][0] != start["counts"]
                or (not zones and fields != start["hourly"])
            ):
                raise ValueError("Non-identical initial state")
            item[mode].update(
                sample=sample, solver=proof["solver_s"], graphics=proof["graphics_s"]
            )
        stats[key] = item
        LOG.info("Checked %s", name)
    return r.save(
        root / "sealed.json",
        {
            "spec": spec,
            "program": r.SEAL,
            "deliveries": markers,
            "decisions": choices,
            "records": stats,
            "code": r.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for name in ("spec", "auto", "operator_result", "choices", "briefing"):
        p.add_argument(name)
    LOG.info("Complete replay seal %s", seal(**vars(p.parse_args())))
