"""Integrity checks common to training, baseline and sealed held-out prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.fart_analysis import drivers, moist
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import cases, physics, weather


def read(p: Path, checksum: str | None = None) -> dict:
    if p.is_symlink() or (checksum is not None and digest(p) != checksum):
        raise ValueError(f"Unrecognized receipt {p}")
    return json.loads(p.read_bytes())


def order(info: dict, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = cases.pairs(info, t)
    if not pairs:
        raise ValueError("Issue outside calendar")
    return (
        np.asarray([s for s, h in pairs]),
        np.asarray([h for s, h in pairs]),
        np.asarray([info["centers"][s] for s, h in pairs]),
    )


def aligned(z, info: dict, t: int, method: str) -> None:
    s, h, a = order(info, t)
    if (
        int(z["issue"]) != t
        or str(z["method"]) != method
        or not np.array_equal(z["site"], s)
        or not np.array_equal(z["lead"], h)
        or ("at" in z and not np.array_equal(z["at"], a))
    ):
        raise ValueError("Unmatched site, valid time or location")


def index(root: Path, info: dict, plan: str, kind: str) -> tuple[str, dict]:
    g = info["group"]
    path = root / "storm" / g / kind
    p = path / "method.json"
    method = read(p)
    if (
        method["plan"] != plan
        or method["group"] != g
        or method["launches"] != cases.launches(info)
        or method["drivers"] != physics.DRIVER
    ):
        raise ValueError("Invalid plan")
    if kind == "physics":
        if (
            method["code"] != digest(Path(physics.__file__))
            or method["cases"] != digest(Path(cases.__file__))
            or method["solver"] != digest(moist.SOURCE)
            or method["interface"] != digest(Path(moist.__file__))
            or method["apply"] != digest(Path(drivers.__file__))
            or method["projection"] != digest(Path(physics.national_cost.__file__))
            or method["grid"] != digest(physics.national_cost.grid.MASK_FILE)
            or method["lags"] != [-2, -1, 0, 1, 2]
            or method["km"] != 6
            or method["levels"] != 12
            or method["fields"] != list(physics.FEATURES)
            or method["steps"] != list(physics.STEP)
        ):
            raise ValueError("Different physics version")
    elif kind == "weather":
        if (
            method["code"] != digest(Path(weather.__file__))
            or method["fields"] != list(weather.FIELDS)
            or method["lags"] != [-2, -1, 0, 1, 2]
            or any(
                method["sources"][m.__name__] != digest(Path(m.__file__))
                for m in (
                    cases,
                    drivers,
                    weather.col,
                    weather.env,
                    weather.ep,
                    weather.sequence_run,
                    weather.gen,
                )
            )
        ):
            raise ValueError("Different FART version")
    else:
        raise ValueError("Unknown archive")
    return digest(p), method


def check(
    root: Path, info: dict, plan: str, t: int, kind: str, expected: str | None = None
) -> tuple[Path, str, str]:
    m, _ = index(root, info, plan, kind)
    folder = root / "storm" / info["group"] / kind
    path = folder / f"{t}.npz"
    mark = folder / f"{t}.json"
    data = read(mark, expected)
    key = "file" if kind == "physics" else "sha"
    if (
        data["method"] != m
        or data["issue"] != t
        or data["inputs"] != physics.source(root, t)
        or data["count"] != len(cases.pairs(info, t))
        or data["bytes"] != path.stat().st_size
        or path.is_symlink()
        or digest(path) != data[key]
    ):
        raise ValueError("Archive changed")
    if kind == "physics" and (
        data["step"] not in physics.STEP
        or data["end"] != int(order(info, t)[1].max()) + 2
        or not 0 <= data["cfl"] < 1
        or not 0 <= data["residual_mm"] <= 0.01
    ):
        raise ValueError("Unstable physics")
    with np.load(path, allow_pickle=False) as z:
        aligned(z, info, t, m)
        if str(z["source"]) != data["inputs"]["driver"]:
            raise ValueError("Inconsistent initialization")
    return path, digest(mark), m


def complete(root: Path, info: dict, plan: str, kind: str, checksum: str) -> dict:
    m, meta = index(root, info, plan, kind)
    r = read(root / "storm" / info["group"] / kind / "receipt.json", checksum)
    if r["method"] != m or sorted(map(int, r["files"])) != sorted(meta["launches"]):
        raise ValueError("Partial archive")
    return r["files"]
