"""Pair the ATMS pilot with strictly future ASOS and balloon measurements.

The experimental regressions ingest the same environmental columns and
viewing information. Brightness-temperature features are masked in controls.
No CRN data, auxiliary models or forecast-derived satellite products enter.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.observations import LEVELS
from pipeline.plains.products import rh
from pipeline.plains.records import upper_history
from scripts.fart_moisture.microwave_swaths import META, VARIABLES, N
from scripts.fart_moisture.microwave_weather import TIMES, issue_times
from scripts.fart_moisture.surface_pairs import Observations

TARGETS = ("pop2", "pop6", "pop12", "rh700", "rh500")
VIEWS = ("local", "upwind", "combined")


def time_location(t: np.ndarray, pos: np.ndarray) -> np.ndarray:
    phase = t[:, None] * 2 * np.pi / (24 * 365.2425)
    hour = t[:, None] * np.pi / 12.0
    lon, lat, z = pos.T
    return np.stack(
        np.broadcast_arrays(np.cos(phase), np.sin(phase), np.cos(hour), lon, lat, z),
        axis=-1,
    )


def column(
    air: np.ndarray, elevation: np.ndarray, pressure: np.ndarray | None = None
) -> np.ndarray:
    shape = air.shape[:-2]
    p = np.asarray(LEVELS[:5])
    a = air[..., :5, :]
    above = (a[..., 4] > elevation[..., None]) & np.isfinite(a).all(axis=-1)
    if pressure is not None:
        above &= p < pressure[..., None]
    # Retain explicit missing-level masks. Use only genuine above-ground
    # temperature, moisture and wind features. Zero is a masked placeholder.
    only = np.where(above[..., None], a, 0.0)
    t, d, u, v, _z = np.moveaxis(only, -1, 0)
    h = np.where(above, rh(t, d), 0.0)
    return np.stack((above, t, h, u, v), axis=-1).reshape(*shape, -1)


def beam_matrix(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if observation.shape[-1] != N or np.any(~np.isfinite(observation)):
        raise ValueError("Unexpected beam array")
    p = observation[..., 0:1] > 0
    x = observation[..., len(META) :]
    angle = observation[..., 3:4] * np.pi / 180.0
    # Let the learner distinguish colder readings from edge-of-scan cooling.
    cold = np.maximum(242.0 - x[..., :5], 0.0)
    contrast = x[..., :5] - x[..., 4:5]
    cross = contrast[..., :4] * (1.0 - np.cos(angle))
    return observation[..., : len(META)], np.where(
        p, np.concatenate((x, cold, cross), axis=-1), 0.0
    )


@dataclass
class Sample:
    times: np.ndarray
    response: np.ndarray
    reference: np.ndarray
    env: np.ndarray
    local: np.ndarray
    upwind: np.ndarray

    def design(self, view: str, channels: bool) -> tuple[np.ndarray, np.ndarray]:
        if view not in VIEWS:
            raise ValueError("Unknown satellite experiment")
        obs = {
            "local": [self.local],
            "upwind": [self.upwind],
            "combined": [self.local, self.upwind],
        }[view]
        where = []
        extra = []
        for swath in obs:
            geometry, measurement = beam_matrix(swath)
            where.append(geometry)
            extra.append(measurement if channels else np.zeros_like(measurement))
        available = np.logical_or.reduce([x[..., 0] > 0 for x in obs])
        values = np.concatenate([self.env, *where, *extra], axis=-1)
        if not np.isfinite(values).all():
            raise ValueError("Missing eligible predictor")
        return values.astype("f"), available

    @classmethod
    def combine(cls, items: list[Sample]) -> Sample:
        return cls(
            *(
                np.concatenate([getattr(v, k) for v in items])
                for k in cls.__annotations__
            )
        )


def read_year(root: Path, year: int) -> dict[str, Sample]:
    folder = root / f"weather-{year}.npz"
    with (
        np.load(folder, allow_pickle=False) as f,
        np.load(root / f"observations-{year}.npz", allow_pickle=False) as obs,
    ):
        t = issue_times(year)
        if (
            not np.array_equal(f["issue"], t)
            or not np.array_equal(obs["issue"], t)
            or not np.array_equal(f["lead"], TIMES[1:])
            or tuple(obs["names"]) != VARIABLES
            or str(obs["weather"]) != hashlib.sha256(folder.read_bytes()).hexdigest()
        ):
            raise ValueError("Mixed launch or swath archive")
        meta = json.loads(str(f["stations"]))
        locations = np.array(meta["coordinates"])
        ids = np.asarray(meta["site_ids"])
        station = Observations(year, ids)
        pred = f["forecast"]
        matched = {}
        for j, h in enumerate(TIMES[1:]):
            data = pred[:, j]
            p = data[..., 10]
            surface = data[..., :21]
            profile = column(
                data[..., 27:].reshape(len(t), len(ids), 5, 5),
                data[..., 26],
                data[..., 21],
            )
            basis = time_location(t + h, locations)
            features = np.concatenate(
                (basis, surface, profile, np.sqrt(p[..., None].clip(0.0, 1.0))), axis=-1
            )
            target = np.stack([station.at(int(valid))[:, 7] for valid in t + h])
            matched[f"pop{h}"] = Sample(
                t, target, p, features, obs["local"], obs["upwind"][:, j]
            )
        del station
        air = f["air"]
        sondes = f["sondes"]
        anchor = t + 2
        if not np.all(anchor % 12 == 0):
            raise ValueError("Wrong balloon times")
        actual = upper_history(int(anchor[0]), int(anchor[-1]))[
            (anchor - anchor[0]) // 12
        ]
        basis = time_location(anchor, sondes)
        profile = column(air, sondes[:, 2])
        for idx in (2, 3):
            use = (air[..., idx, 4] > sondes[:, 2]) & (
                actual[..., idx, 4] > sondes[:, 2]
            )
            prior = rh(air[..., idx, 0], air[..., idx, 1]) * 0.01
            truth = np.where(
                use, rh(actual[..., idx, 0], actual[..., idx, 1]) * 0.01, np.nan
            )
            features = np.concatenate(
                (basis, profile, f["spread"][..., idx, :]), axis=-1
            )
            eligible = air[..., idx, 4] > sondes[:, 2]
            matched[f"rh{LEVELS[idx]}"] = Sample(
                t,
                truth,
                np.where(eligible, prior, 0.0),
                np.where(eligible[..., None], features, 0.0),
                obs["sonde"],
                obs["origin"],
            )
    return matched
