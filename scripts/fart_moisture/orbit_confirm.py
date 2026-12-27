"""Freeze microwave coefficients on 2025, then evaluate on other dates.

The primary target is projected 500 hPa RH MAE at F02–13. Other pressure
surfaces and flight offsets are secondary. The matched control can use the
same beam geometry, sampling times and forecast but no microwave radiances.
Report the best separately selected brightness-blind regression as well.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.fart_moisture.microwave_fit import PENALTIES, Fit
from scripts.fart_moisture.orbit_fit import (
    REFERENCE,
    TARGET,
    VIEWS,
    Spec,
    code,
    digest,
    evaluate,
)
from scripts.fart_moisture.orbit_pairs import LAYERS, Pairs
from scripts.fart_moisture.orbit_projection import sha

LOG = logging.getLogger(__name__)


def best(entries: list[dict], level: int, j: int, arm: int) -> Spec:
    designs = [Spec(**r["spec"]) for r in entries]
    expected = {Spec(level, j, v, m, p) for v, m in VIEWS for p in PENALTIES}
    if len(designs) != len(expected) or set(designs) != expected or arm not in (1, 2):
        raise ValueError("All development comparisons are required")
    scores = np.array([r["projected"]["rh"]["mae"][arm] for r in entries])
    if not np.isfinite(scores).all():
        raise ValueError("Missing development score")
    return designs[int(np.argmin(scores))]


def write_fits(
    dest: Path, train: list[Pairs], dev: Pairs, spec: Spec, prefix: str
) -> dict:
    files = {}
    fits = spec.train(train)
    status, _ = evaluate(dev, spec, fits, True)
    for i, f in enumerate(fits):
        name = f"{prefix}-{REFERENCE[i + 1]}.npz"
        files[name] = f.save(dest / name)
    return {
        "spec": asdict(spec),
        "files": files,
        "development": status["projected"]["rh"],
    }


def freeze(root: Path) -> None:
    dest = root / "selection"
    if dest.exists():
        raise FileExistsError(dest)
    train = [Pairs.read(root, y) for y in (2023, 2024)]
    dev = Pairs.read(root, 2025)
    hashes = {str(y): digest(root, y) for y in (2023, 2024, 2025)}
    lock = {
        "target": TARGET,
        "order": list(REFERENCE),
        "code": code(),
        "inputs": hashes,
        "fits": {},
    }
    selected = {}
    for level in LAYERS:
        for j in range(3):
            prefix = f"{level}-{j}"
            src = root / f"dev-{prefix}.json"
            full = json.loads(src.read_bytes())
            if (
                full["is_pilot"]
                or full["inputs"] != hashes
                or full["code"] != lock["code"]
                or full["protocol"] != TARGET
            ):
                raise ValueError("Mismatched development forecasts")
            selected[prefix] = (
                sha(src),
                *[best(full["reports"], level, j, i) for i in (2, 1)],
            )
    dest.mkdir()
    for prefix, (checksum, spec, blind) in selected.items():
        LOG.info("Fit %s %s", prefix, spec)
        pair = write_fits(dest, train, dev, spec, prefix)
        comparison = (
            pair
            if spec == blind
            else write_fits(dest, train, dev, blind, prefix + "-blind_choice")
        )
        lock["fits"][prefix] = {
            "development_file": checksum,
            "pair": pair,
            "comparator": comparison,
        }
    file = dest / "frozen.json"
    file.write_text(json.dumps(lock, sort_keys=True, allow_nan=False, indent=1) + "\n")
    LOG.info("Frozen %s", sha(file))


def read_fits(folder: Path, record: dict) -> tuple[Spec, tuple[Fit, Fit]]:
    spec = Spec(**record["spec"])
    models = {}
    for name, checksum in record["files"].items():
        if name != Path(name).name or not name.endswith(".npz"):
            raise ValueError("Unexpected calibration path")
        fit = Fit.load(folder / name, checksum)
        if (
            fit.view != spec.view
            or fit.target != "rh" + str(spec.level)
            or fit.channels in models
        ):
            raise ValueError("Unexpected calibration identity")
        models[fit.channels] = fit
    return spec, (models[False], models[True])


def verify(root: Path, selection: str) -> dict:
    folder = root / "selection"
    path = folder / "frozen.json"
    if sha(path) != selection:
        raise ValueError("Expected immutable selection digest")
    lock = json.loads(path.read_bytes())
    if (
        lock["target"] != TARGET
        or lock["code"] != code()
        or lock["order"] != list(REFERENCE)
        or lock["inputs"] != {str(y): digest(root, y) for y in (2023, 2024, 2025)}
        or set(lock["fits"]) != {f"{level}-{j}" for level in LAYERS for j in range(3)}
    ):
        raise ValueError("Forecast inputs, predictions or verification code changed")
    fits = {}
    for key, info in lock["fits"].items():
        if info["development_file"] != sha(root / f"dev-{key}.json"):
            raise ValueError("Invalid development receipt")
        pair = read_fits(folder, info["pair"])
        other = read_fits(folder, info["comparator"])
        for spec, _ in (pair, other):
            if key != f"{spec.level}-{spec.anchor}":
                raise ValueError("Mismatched target")
        fits[key] = (pair, other)
    return fits


def confirm(root: Path, selection: str) -> None:
    fits = verify(root, selection)
    path = root / "confirmation.json"
    if path.exists():
        raise FileExistsError(path)
    data = Pairs.read(root, 2026)
    outcomes = {
        "inputs": digest(root, 2026),
        "selection": selection,
        "checks": data.air.verify(),
        "reports": {},
    }
    for key, (primary, alternate) in sorted(fits.items()):
        report, track = evaluate(data, *primary, full=True)
        other, second = evaluate(data, *alternate, full=True)
        if not np.array_equal(
            track["projected_truth"], second["projected_truth"], equal_nan=True
        ):
            raise ValueError("Mismatched balloon observations")
        report["blind_selection"] = {
            "spec": other["spec"],
            "projected": other["projected"]["rh"]["mae"][1],
            "anchor": other["anchor"]["rh"]["mae"][1],
        }
        outcomes["reports"][key] = report
        LOG.info("%s %s", key, report["projected"]["rh"])
        with (root / f"matched-{key}.npz").open("wb") as f:
            np.savez_compressed(
                f,
                **track,
                issue=data.air.t,
                lead=data.air.lead[:, primary[0].anchor],
                blind_selected=second["projected_rh"][:, :, 1],
            )
    path.write_text(json.dumps(outcomes, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    command = p.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze", action="store_true")
    command.add_argument("--confirm")
    a = p.parse_args()
    if a.freeze:
        freeze(a.root)
    else:
        confirm(a.root, a.confirm)
