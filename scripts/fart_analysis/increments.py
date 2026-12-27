"""Learn bounded sensor increments from withheld simultaneous soundings.

FART already learns from surface reports and older radiosondes. Use departures
from earlier FART predictions as possible *residual* information. Fit only
with the measured launch that would have arrived two hours later. Reliability
multipliers go to zero where no observations support the increment.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.products import rh
from pipeline.plains.records import coordinates, upper_history
from scripts.fart_analysis import synoptic
from scripts.fart_analysis.background import NLEVEL, Mesh, valid
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.mapping import Stencil
from scripts.fart_analysis.reports import Local, layer_departures

LOG = logging.getLogger(__name__)


def pressure_push(mesh: Mesh, p: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Acceleration over one hour for a missing pressure gradient. Paired faces only."""
    grid = mesh.field(p)
    w = mesh.field(weight)
    g = mesh.geometry

    def face(axis: int) -> np.ndarray:
        d = np.roll(grid, -1, axis) - np.roll(grid, 1, axis)
        good = (np.roll(w, -1, axis) > 0.12) & (np.roll(w, 1, axis) > 0.12) & (w > 0.12)
        if axis:
            good[:, [0, -1]] = False
        else:
            good[[0, -1], :] = False
        return np.where(good, 0.5 * d, 0)

    a, b = face(1), face(0)
    grad = np.stack(
        [a * g.col_east + b * g.row_east, a * g.col_north + b * g.row_north], -1
    )
    return np.clip(grad[mesh.mask] * (-100 * 3600 / 1.18), -6, 6).astype("f")


def features(
    mesh: Mesh,
    g: np.ndarray,
    u: np.ndarray,
    station: np.ndarray,
    sonde: np.ndarray,
    beam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return humidity, geometry-only humidity and vector wind predictors."""
    ok = valid(u, g)

    def level(a: np.ndarray) -> np.ndarray:
        return np.broadcast_to(a[:, None], ok.shape)

    def stack(*fields: np.ndarray) -> np.ndarray:
        return np.where(ok[..., None], np.stack(fields, axis=-1), 0).astype("f")

    height = (u[..., 4] - g[:, 5, None]).clip(min=0)
    taper = np.exp(-height / 1400)
    near = np.exp(-height / 450)
    a, b, c, dt, dd, bar = map(level, station[:, :6].T)
    ex = pressure_push(mesh, station[:, 5], station[:, 8])
    dx, dy = map(level, ex.T)
    h, x, y = sonde[..., :3].transpose(2, 0, 1)
    # Missing neighbors are masked before any vertical operation.
    h, x, y = [np.where(ok, z, 0) for z in (h, x, y)]

    def neighbor(z: np.ndarray) -> np.ndarray:
        return 0.5 * (
            np.pad(z[:, :-1], ((0, 0), (1, 0))) + np.pad(z[:, 1:], ((0, 0), (0, 1)))
        )

    def wind(
        v: np.ndarray,
        r: np.ndarray,
        aloft: np.ndarray,
        cross: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
    ) -> np.ndarray:
        return stack(
            taper * v, near * v, taper * r, d, e, aloft, cross, neighbor(aloft)
        )

    # Shared coefficients for E and N. Cross axes rotate consistently.
    flow = np.stack((wind(b, -c, x, -y, dx, -dy), wind(c, b, y, x, dy, dx)), axis=-2)
    low = stack(
        taper * a, near * a, dd * taper, dt * taper, bar * taper, h, neighbor(h)
    )
    # Every satellite column carries the identical reliability factor. Age,
    # footprint distance, sample count and limb geometry can explain effects
    # in the control. Only the full prediction sees measured brightness.
    mask, age, sat, angle, distance, count = beam[:, :6].T
    strength = (
        mask
        * np.exp(-age / 8)
        * (1 - 0.2 * (angle / 55) ** 2)
        * np.clip(count / 8, 0, 1)
        / (1 + (distance / 49) ** 2)
    )
    view = 1 - np.cos(np.deg2rad(angle))
    temp = np.where(ok, u[..., 0], 0)
    humid = np.where(ok, rh(u[..., 0], u[..., 1]) * 0.01 - 0.5, 0)
    t0 = temp[:, 3]
    context = np.column_stack(
        [
            mask,
            (sat - 20.5) * 2,
            age / 5,
            view,
            distance / 32,
            count / 16,
            mesh.nodes[:, 1] / 40 - 1,
            mesh.nodes[:, 2] / 1500,
            (g[:, 1] - 5) / 20,
            (t0 + 15) / 20,
            np.where(ok, (temp - t0[:, None]) / 30, 0),
            humid,
        ]
    )
    geom = (strength[:, None] * context).astype("f")
    bt = beam[:, 6:11]
    spread = beam[:, 11:16]
    difference = bt[:, :-1] - bt[:, 1:]
    thermal = (bt - 250) / 20
    values = np.column_stack(
        [
            thermal,
            difference / 10,
            spread / 7,
            np.maximum(240 - bt, 0) / 20,
            (bt[:, :4] - bt[:, 4:]) * view[:, None] / 10,
            thermal * (t0[:, None] + 15) / 20,
        ]
    )
    radiance = (strength[:, None] * values).astype("f")

    def join(extra: np.ndarray) -> np.ndarray:
        z = np.broadcast_to(extra[:, None], (*ok.shape, extra.shape[1]))
        return np.concatenate([low, np.where(ok[..., None], z, 0)], axis=-1)

    return join(np.column_stack((geom, radiance))), join(geom), flow


def regression(
    x: np.ndarray, y: np.ndarray, error: float, penalty: float
) -> np.ndarray:
    """No intercept. Without information the prior correction is exactly zero."""
    ok = np.isfinite(y) & np.isfinite(x).all(-1)
    x = x[ok].astype(float)
    y = y[ok].astype(float)
    if len(y) < 150 or np.max(np.abs(y)) > 170:
        raise ValueError("Unusable flight sample")
    scale = np.sqrt(np.mean(x**2, axis=0)).clip(0.04)
    a = x / scale
    w = np.ones(len(y))
    ridge = np.eye(a.shape[1]) * penalty * len(y)
    for _ in range(4):
        xt = a.T * w
        beta = np.linalg.solve(xt @ a + ridge, xt @ y)
        w = np.minimum(1, error / np.maximum(np.abs(y - a @ beta), 1e-6))
    return (beta / scale).astype("f")


@dataclass
class Adjustment:
    humidity: np.ndarray
    geometry: np.ndarray
    vector: np.ndarray

    @classmethod
    def train(cls, weather: tuple[np.ndarray, ...]) -> Adjustment:
        x, geom, v, y = weather

        def scalar(f: np.ndarray) -> np.ndarray:
            return np.stack(
                [regression(f[:, j], y[:, j, 0], 26, 0.018) for j in range(NLEVEL)]
            )

        wind = np.stack(
            [
                regression(
                    v[:, j].reshape(-1, v.shape[-1]), y[:, j, 1:].reshape(-1), 5, 0.045
                )
                for j in range(NLEVEL)
            ]
        )
        return cls(scalar(x), scalar(geom), wind)

    def predict(self, f: tuple[np.ndarray, ...], control: bool = False) -> np.ndarray:
        x, geo, wind = f
        air = np.einsum(
            "nlf,lf->nl",
            geo if control else x,
            self.geometry if control else self.humidity,
        )
        uv = np.einsum("nlvf,lf->nlv", wind, self.vector)
        # No extrapolation beyond plausible launch adjustments.
        uv *= np.minimum(1, 4 / np.maximum(0.001, np.linalg.norm(uv, axis=-1)))[
            ..., None
        ]
        return np.concatenate((np.clip(air, -22, 22)[..., None], uv), axis=-1)

    @classmethod
    def load(cls, root: Path) -> Adjustment:
        with np.load(root / "coefficients.npz", allow_pickle=False) as f:
            if not np.array_equal(f["years"], [2023, 2024]):
                raise ValueError("Unexpected fit period")
            return cls(f["humidity"], f["geometry"], f["vector"])


def examples(root: Path, year: int, local: Local) -> tuple:
    """No call to this function can open a 2026 verification flight."""
    times = synoptic.times(year)
    mesh = local.mesh
    stencil = Stencil.create(mesh, mesh.at)
    truth = upper_history(int(times[0]), int(times[-1]))
    z = coordinates(catalog()["balloons"])[mesh.ids, 2]
    results = []
    for t in times:
        with np.load(root / "synoptic" / f"{t}.npz", allow_pickle=False) as f:
            if int(f["previous"]) != t - 12 or int(f["t"]) != t:
                raise ValueError("Forecast flight lag changed")
            s = local.surface(f["s"], f["expect_s"])
            a = local.upper(int(t), f["a"], f["expect_a"])
            g, u = f["ground"], f["air"]
            predictors = features(mesh, g[: mesh.n], u[: mesh.n], s, a, f["beam"])
        mask = valid(u[: mesh.n], g[: mesh.n])
        values = []
        for x in predictors:
            mapped = stencil.apply(x.reshape(mesh.n, NLEVEL, -1), mask)
            values.append(mapped.reshape(-1, *x.shape[1:]))
        meas = truth[(t - times[0]) // 12, mesh.ids, :NLEVEL]
        diff = layer_departures(meas, u[mesh.n :], z)
        good = valid(u[mesh.n :], g[mesh.n :])
        results.append((*values, np.where(good[..., None], diff, np.nan)))
    return tuple(np.concatenate(rows) for rows in zip(*results, strict=True))


def measure(fit: Adjustment, sample: tuple) -> dict:
    rows = {}
    y = sample[-1]
    for k, p in [
        ("base", 0.0),
        ("geometry", fit.predict(sample[:3], True)),
        ("reports", fit.predict(sample[:3])),
    ]:
        d = y - p
        rows[k] = {
            "rh_mae": np.nanmean(np.abs(d[..., 0]), axis=0).tolist(),
            "wind_vrmse": np.sqrt(
                np.nanmean((d[..., 1:] ** 2).sum(-1), axis=0)
            ).tolist(),
        }
    return {
        "rh_n": np.isfinite(y[..., 0]).sum(0).tolist(),
        "wind_n": np.isfinite(y[..., 1:]).all(-1).sum(0).tolist(),
        **rows,
    }


def run(root: Path) -> None:
    dest = root / "coefficients.npz"
    if dest.exists():
        raise FileExistsError("Keep the fitted response fixed")
    q = Local(Mesh.build())
    training = tuple(
        np.concatenate(item)
        for item in zip(*(examples(root, y, q) for y in (2023, 2024)), strict=True)
    )
    model = Adjustment.train(training)
    np.savez(
        dest,
        years=[2023, 2024],
        humidity=model.humidity,
        geometry=model.geometry,
        vector=model.vector,
    )
    LOG.info("Frozen calibration %s", digest(dest))
    report = {
        "sha": digest(dest),
        "training": measure(model, training),
        "development": measure(model, examples(root, 2025, q)),
    }
    LOG.info("2025 report %s", freeze(root / "synoptic.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(p.parse_args().root)
