"""Bounded per-band decisions, with no point edits and no execution of text."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_agent.environment import coordinates


@dataclass(frozen=True)
class Band:
    name: str
    center: tuple[int, int]
    width_km: float
    evidence: str
    hours: np.ndarray


def parse(item: dict, radar: np.ndarray) -> Band:
    if set(item) != {"name", "center", "width_km", "evidence", "hours"}:
        raise ValueError("Unrecognized storm decision")
    if (
        not isinstance(item["name"], str)
        or not 1 <= len(item["name"]) <= 64
        or not isinstance(item["evidence"], str)
        or not 20 <= len(item["evidence"]) <= 500
        or len(item["center"]) != 2
        or not all(type(x) is int and 0 <= x < f.N for x in item["center"])
        or not 65 <= item["width_km"] <= 210
    ):
        raise ValueError("Invalid band identifier, scale or center")
    x, y = item["center"]
    region = radar[f.PAD + y - 12 : f.PAD + y + 13, f.PAD + x - 12 : f.PAD + x + 13]
    if (region >= 20).sum() < 12:
        raise ValueError("Missing observed support for a band")
    if len(item["hours"]) != 4 or any(
        len(row) != 3 or not all(type(v) in (int, float) for v in row)
        for row in item["hours"]
    ):
        raise ValueError("Need two velocities and a water multiplier for each hour")
    a = np.array(item["hours"], dtype="f")
    if (
        not np.isfinite(a).all()
        or (np.hypot(*a[:, :2].T) > 25).any()
        or (a[:, 2] < 0.50).any()
        or (a[:, 2] > 1.50).any()
    ):
        raise ValueError("Decision exceeds bounds")
    return Band(item["name"], (x, y), item["width_km"], item["evidence"], a)


def validate(file: dict, stamp: str, pin: str, radar: np.ndarray) -> list[Band]:
    if (
        set(file) != {"issue", "observations", "bands"}
        or file["issue"] != stamp
        or file["observations"] != pin
        or len(pin) != 64
        or not 1 <= len(file["bands"]) <= 5
        or len({x["name"] for x in file["bands"]}) != len(file["bands"])
    ):
        raise ValueError("Unbound or incomplete decisions")
    return [parse(b, radar) for b in file["bands"]]


def apply(bands: list[Band], h: int) -> np.ndarray:
    """Smooth corrections move with the launch parcels. Overlap cannot compound."""
    if h not in f.HOURS:
        raise ValueError("Unregistered hour")
    x, y = coordinates()
    total = np.zeros_like(x)
    deltas = np.zeros((3, *x.shape), dtype="f")
    for band in bands:
        span = band.width_km / f.RES
        i, j = band.center
        a = np.exp(-0.5 * ((x - f.PAD - i) ** 2 + (y - f.PAD - j) ** 2) / span**2)
        total += a
        du, dv, factor = band.hours[h - 1]
        deltas += np.stack((a * du, a * dv, a * (factor - 1)))
    deltas /= np.maximum(total, 1)
    deltas[2] += 1
    return deltas
