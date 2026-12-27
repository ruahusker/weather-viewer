"""Independent pressure-level verification and paired errors by weather period.

The 2026 path requires an explicitly sealed prediction inventory. The launch
and integration processes cannot import any of these observations from here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.kinematics import KNOT
from pipeline.plains.products import rh
from pipeline.plains.records import coordinates, upper_history
from scripts.fart_analysis.background import NLEVEL, schedule, valid
from scripts.fart_analysis.calendar import digest, issues
from scripts.fart_analysis.integrate import truth_free
from scripts.fart_moisture.orbit_weather import sites


@dataclass
class Cases:
    time: np.ndarray
    h: np.ndarray
    active: np.ndarray
    z: np.ndarray
    observed: np.ndarray
    control: np.ndarray
    original: np.ndarray
    increments: np.ndarray

    @classmethod
    def read(cls, root: Path, year: int, expected: str | None = None) -> Cases:
        inventory = root / "hourly" / f"inventory-{year}.json"
        if year == 2026 and (not expected or digest(inventory) != expected):
            raise ValueError(
                "The 2026 observation join requires the frozen source hash"
            )
        receipt = json.loads(inventory.read_bytes())
        ts = issues(year)
        if [x["issue"] for x in receipt["cases"]] != ts.tolist():
            raise ValueError("Wrong forecast inventory")
        ids = np.array(sites()["ids"])
        points = coordinates(catalog()["balloons"])[ids]
        first = int(ts.min())
        # Read outcomes only in this verification program.
        truth = upper_history(first, int(ts.max()) + 60)
        items = []
        for t in ts:
            p = truth_free(root, int(t))
            if digest(p) != receipt["files"][str(t)]:
                raise ValueError("Changed forecast")
            with np.load(p, allow_pickle=False) as f:
                h, g, u, radar, update = [
                    f[k] for k in ("lead", "ref_ground", "ref_air", "radar", "update")
                ]
                if json.loads(str(f["meta"]))["issue"] != t or not np.array_equal(
                    h, schedule(int(t))
                ):
                    raise ValueError("Clock disagreement")
            obs = truth[(t + h) // 12 - first // 12][:, ids, :NLEVEL]
            active = (
                valid(u, g)
                & (u[..., 4] > points[:, 2, None])
                & (obs[..., 4] > points[:, 2, None])
            )

            def physical(a: np.ndarray) -> np.ndarray:
                return np.concatenate(
                    [rh(a[..., 0], a[..., 1])[..., None], a[..., 2:4] * KNOT], -1
                )

            raw = physical(u)
            for i, k in enumerate(h):
                if k < len(radar):
                    u[i, :, :3, 2:4] += radar[k]
            target = physical(obs)
            reference = physical(u)
            if not all(np.isfinite(x).all() for x in (reference, raw, update)):
                raise ValueError("Missing atmospheric forecast")
            items.append(
                (
                    h,
                    active,
                    np.where(active[..., None], target, np.nan),
                    reference,
                    raw,
                    update,
                )
            )
        h, active, target, reference, raw, update = (
            np.stack(group) for group in zip(*items, strict=True)
        )
        return cls(ts, h, active, points, target, reference, raw, update)

    def raw(self, name: str) -> np.ndarray:
        if name == "r29":
            return self.control
        if name == "without_wind":
            return self.original
        q = {"independent": 0, "joint": 1, "geometry": 2}[name]
        return self.apply(self.increments[..., q], self.increments[..., 3:5])

    def apply(self, humidity: np.ndarray, vector: np.ndarray) -> np.ndarray:
        forecast = self.original.copy()
        forecast[..., 0] = (forecast[..., 0] + humidity).clip(0, 100)
        forecast[..., 1:] += vector
        return forecast


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    d = p - y
    return {"humidity": abs(d[..., 0]), "wind": (d[..., 1:] ** 2).sum(-1)}


def stats(x: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(x)
    return {
        "count": int(valid.sum()),
        "average": float(x[valid].mean()) if valid.any() else None,
    }


def compact(c: Cases, forecast: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, p in forecast.items():
        err = metrics(c.observed, p)
        values = {}
        for key, a in err.items():

            def aggregate(
                arr: np.ndarray, axis: tuple[int, ...], key: str = key
            ) -> list:
                x = np.nanmean(arr[..., :4], axis=axis, dtype="f8")
                return (x if key == "humidity" else np.sqrt(x)).tolist()

            values[key] = [
                aggregate(a, (0, 2, 3)),
                aggregate(a[:, 1:], (0, 1, 2)),
                aggregate(a, (0, 1, 2, 3)),
            ]
        out[name] = values
    return out
