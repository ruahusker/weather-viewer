"""Guided hydrostatic forecast before reflectivity generation.

A local C++ kernel evolves pressure, perturbation winds, potential temperature,
specific humidity and two forms of condensed water. All external tendencies
come from the same FART launch. Rain is a proxy for conditioning the generator.
This experiment has no import, hook or write into the operational forecast.
"""

from __future__ import annotations

import ctypes as ct
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.observations import LEVELS
from scripts.fart_analysis.calendar import digest

LOG = logging.getLogger(__name__)
SOURCE = Path(__file__).with_name("moist_model.cpp")
LID = 250.0
SIGMA_PRESSURE = np.array(LEVELS, dtype="f")
DT = {3: 5, 6: 9, 9: 12, 12: 18, 15: 20, 18: 25, 24: 36, 30: 45, 60: 90}
OUTPUT = (
    "rain",
    "condensed",
    "evaporated",
    "mean_lift",
    "cloud",
    "falling",
    "import",
    "forcing",
    "initial",
    "remaining",
    "max_cfl",
    "pressure_change",
    "wind_change",
    "peak_lift",
    "latent",
    "plume_energy",
    "plume_water",
    "overturn",
)
SAVED = (
    "rain",
    "condensed",
    "evaporated",
    "mean_lift",
    "cloud",
    "falling",
    "pressure_change",
    "plume_energy",
    "plume_water",
    "overturn",
)
FIELDS = [OUTPUT.index(k) for k in SAVED]


def compile_model(directory: Path) -> ct.CDLL:
    directory.mkdir(parents=True, exist_ok=True)
    lib = directory / (
        "moist-"
        + digest(SOURCE)[:18]
        + (".dylib" if sys.platform == "darwin" else ".so")
    )
    if not lib.exists():
        tmp = lib.with_suffix(".partial")
        subprocess.run(
            [
                "c++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(SOURCE),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    handle = ct.CDLL(str(lib.resolve()))
    int_array = np.ctypeslib.ndpointer(
        dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    float_array = np.ctypeslib.ndpointer(
        dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    handle.advance.argtypes = (
        [ct.c_int] * 5 + [ct.c_float, int_array] + [float_array] * 14
    )
    handle.advance.restype = ct.c_int
    return handle


@dataclass
class Domain:
    nb: np.ndarray
    geo: np.ndarray
    rotate: np.ndarray
    km: int
    mask: np.ndarray

    @classmethod
    def project(cls, g: Geometry, km: int) -> Domain:
        mask = g.mask
        if not mask.any():
            raise ValueError("Empty atmosphere")
        n = int(mask.sum())
        ids = np.full(mask.shape, -1, np.int32)
        ids[mask] = np.arange(n, dtype="i4")
        pad = np.pad(ids, 1, constant_values=-1)
        nb = np.column_stack(
            [
                x[mask]
                for x in (pad[1:-1, 2:], pad[1:-1, :-2], pad[2:, 1:-1], pad[:-2, 1:-1])
            ]
        )
        nb = np.where(nb < 0, ids[mask, None], nb).astype("i4")
        coeff = np.column_stack(
            [x[mask] for x in (g.col_east, g.row_east, g.col_north, g.row_north)]
        ).astype("f") * (km * 1000.0)
        c, r, ce, rn = coeff.T
        span = (
            cv2.distanceTransform(np.pad(mask, 1).astype("u1"), cv2.DIST_L2, 5)[
                1:-1, 1:-1
            ][mask]
            * km
        )
        sponge = np.clip(1 - span / 120, 0, 1) ** 2
        geo = np.column_stack(
            (c * c + ce * ce, r * r + rn * rn, g.coriolis[mask], sponge)
        ).astype("f")
        if (
            not np.isfinite(geo).all()
            or np.min(geo[:, :2]) < 0.45
            or np.max(geo[:, :2]) > 2.1
        ):
            raise ValueError("Grid metric")
        return cls(nb, geo, coeff, km, mask)


def interpolate(data: np.ndarray, rot: np.ndarray, levels: int) -> tuple:
    """Interpolate only anchors above the local surface in log pressure."""
    n = len(data)
    if (
        data.shape != (n, 46)
        or rot.shape != (n, 4)
        or not 3 <= levels <= 32
        or not np.isfinite(data).all()
    ):
        raise ValueError("Missing FART columns")
    ground = data[:, :6]
    air = data[:, 6:].reshape(n, 8, 5)
    ps = ground[:, 0]
    if np.any((ps < 420) | (ps > 1120)):
        raise ValueError("Bad surface pressure")
    exists = (SIGMA_PRESSURE < ps[:, None]) & (air[..., 4] > ground[:, 5, None])
    if (np.diff(exists.astype("i1"), axis=1) < 0).any() or not exists[:, -2].all():
        raise ValueError("Broken column")
    frac = 1 - (np.arange(levels, dtype="f") + 0.5) / levels
    p = LID + (ps[:, None] - LID) * frac
    first = np.argmax(exists, axis=1)
    upper = np.maximum(first[:, None], np.searchsorted(-SIGMA_PRESSURE, -p))
    lower = np.maximum(upper - 1, 0)
    use_ground = upper == first[:, None]
    left_p = np.where(use_ground, ps[:, None], SIGMA_PRESSURE[lower])
    right_p = SIGMA_PRESSURE[upper]
    if np.any((left_p < p - 0.001) | (right_p > p + 0.001)):
        raise ValueError("Below-ground extrapolation")
    weight = np.log(left_p / p) / np.log(left_p / right_p)
    rows = np.arange(n)[:, None]
    lo = np.where(use_ground[..., None], ground[:, None, 1:5], air[rows, lower, :4])
    hi = air[rows, upper, :4]
    t, d, u, v = np.moveaxis(lo + weight[..., None] * (hi - lo), -1, 0)
    dew = np.minimum(t, d)
    e = 6.112 * np.exp(17.67 * dew / (243.5 + dew))
    q = 0.622 * e / (p - 0.378 * e)
    theta = (t + 273.15) * (1000 / p) ** (287.05 / 1004.0)
    cx, ry, nx, ny = rot.T[:, :, None]
    ref = np.stack(
        (theta, q, KNOT * (cx * u + nx * v), KNOT * (ry * u + ny * v)), axis=-1
    ).astype("f")
    if (
        not np.isfinite(ref).all()
        or np.min(q) < 0
        or np.max(q) > 0.08
        or np.max(abs(ref[..., 2:])) > 170
    ):
        raise ValueError("Invalid guiding state")
    return np.ascontiguousarray(ps - LID, dtype="f"), np.ascontiguousarray(ref)


def reference(data: np.ndarray, mesh: Domain, levels: int) -> tuple:
    mass = np.empty(len(data), "f")
    ref = np.empty((len(data), levels, 4), "f")
    for i in range(0, len(data), 16000):
        sl = slice(i, i + 16000)
        mass[sl], ref[sl] = interpolate(data[sl], mesh.rotate[sl], levels)
    # Terrain following pressure coordinates require representative area
    # heights. Projecting onto individual mountain summits creates unresolved
    # pressure steps. Smooth only valid, interpolated sigma layers. Use the
    # layer mass when smoothing vapor and potential temperature.
    mask = mesh.mask
    width = max(1.25, 15 / mesh.km)
    w = np.zeros(mask.shape, "f")
    w[mask] = mass

    def average(values: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(values, (0, 0), width, borderType=cv2.BORDER_CONSTANT)

    local = average(w)[mask]
    grid = np.zeros((*mask.shape, 4), "f")
    for k in range(levels):
        grid[mask] = ref[:, k] * mass[:, None]
        ref[:, k] = average(grid)[mask] / local[:, None]
    mass = local / average(mask.astype("f"))[mask]
    surface = np.zeros((len(mass), 2), "f")
    ps, t, d = data[:, :3].T
    dew = np.minimum(t, d)
    es = 6.112 * np.exp(17.67 * dew / (243.5 + dew))
    surface[:, 0] = (273.15 + t) * (1000 / ps) ** (287.05 / 1004.0)
    surface[:, 1] = 0.622 * es / (ps - 0.378 * es)
    return mass, ref, surface


class Solver:
    def __init__(
        self, lib: ct.CDLL, mesh: Domain, initial: tuple, workers: int, dt: int
    ):
        p, x, _ = initial
        self.n, self.nz, _ = x.shape
        n, k = self.n, self.nz
        if (
            p.shape != (n,)
            or not 3 <= k <= 32
            or x.shape != (n, k, 4)
            or mesh.nb.shape != (n, 4)
            or mesh.geo.shape != (n, 4)
            or mesh.nb.min() < 0
            or mesh.nb.max() >= n
            or mesh.km not in DT
            or dt <= 0
            or 1800 % dt != 0
            or not 1 <= workers <= min(n, 16)
        ):
            raise ValueError("Bad mesh or time step")
        self.mesh = mesh
        self.workers = workers
        self.steps = 3600 // dt
        self.lib = lib
        self.mass = p.copy()
        self.state = np.zeros((n, k, 6), "f")
        self.state[..., :2] = x[..., :2]
        for j in range(2):
            self.state[..., 4 + j] = 0.5 * (
                x[..., 2 + j] + x[mesh.nb[:, 2 * j], :, 2 + j]
            )
        self.temp = np.empty_like(self.state)
        self.spare = np.empty(n, "f")
        self.refm = np.empty(n, "f")
        self.slope = np.empty((n, k, 3), "f")
        self.history = np.empty((n, len(OUTPUT)), "f")

    def advance(self, left: tuple, right: tuple, index: int) -> np.ndarray:
        for m, x, s in (left, right):
            if (
                s.shape != (self.n, 2)
                or m.shape != (self.n,)
                or x.shape != (self.n, self.nz, 4)
            ):
                raise ValueError("Bad guide size")
        if index not in (0, 1, 2):
            raise ValueError("Wrong guidance interval")
        status = self.lib.advance(
            self.n,
            self.nz,
            self.steps,
            self.workers,
            index,
            self.mesh.km * 1000.0,
            self.mesh.nb,
            self.mesh.geo,
            left[0],
            right[0],
            left[1],
            right[1],
            left[2],
            right[2],
            self.mass,
            self.spare,
            self.state,
            self.temp,
            self.slope,
            self.refm,
            self.history,
        )
        if status != 0:
            raise ValueError(
                f"Unstable {'transport' if status > 0 else 'wind'} at cell {abs(status) - 1}"
            )
        return self.history


def audit(v: np.ndarray) -> dict:
    if not np.isfinite(v).all() or v.shape[1] != len(OUTPUT) or (v[:, :6] < 0).any():
        raise ValueError("Bad precipitation diagnostic")
    water = v[:, 8] + v[:, 6] + v[:, 7] - v[:, 9] - v[:, 0]
    if abs(water).max() > 0.01 or v[:, 10].max() >= 1:
        raise ValueError("Open water budget or unstable transport")
    return {
        "water_max_mm": float(abs(water).max()),
        "water_rms_mm": float(np.sqrt(np.mean(water**2))),
        "means": dict(zip(OUTPUT, v.mean(0, dtype="d").tolist(), strict=True)),
        "maxima": dict(zip(OUTPUT, v.max(0).tolist(), strict=True)),
        "min_dp": float(v[:, 11].min()),
        "wet_fraction": float(np.mean(v[:, 0] >= 0.1)),
        "cloud_fraction": float(np.mean(v[:, 4] >= 0.01)),
    }
