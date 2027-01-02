"""A station graph for pressure evolution and surface flow in the coastal Pacific.

The absolute reference is a measured, lagged buoy observation at each site.
Wind and pressure tendencies can propagate between moorings. Attention also
sees relative position and station separation. Timing, season, and a compact
summary of GOES and ATMS radiances are independent inputs. No storm track,
forecast precipitation or numerical weather guidance is supplied.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from . import pacific_cyclone as cyc
from . import pacific_obs as reports

VERSION = "r38-mooring-1"
ANALYSIS_VERSION = "oi1"
LAGS = (1, 2, 3, 4, 5, 6, 7, 9, 13, 19, 25)
KNOTS = (1, 3, 6, 9, 12, 15, 18)
LEADS = 18
N = len(reports.SITES)
EXTRA = (("flow", 25, 12), ("ir", 13, 12), ("microwave", 13, 6))
SENSOR = sum(size + 2 for _, size, _ in EXTRA)
INPUT = 6 * len(LAGS) + 6 + SENSOR
HOLD = np.isin(list(reports.SITES), reports.BLIND)


def distance() -> np.ndarray:
    lat, lon = cyc.COORDS.T
    dx = (
        (lon[None] - lon[:, None])
        * 111.2
        * np.cos(np.deg2rad((lat[None] + lat[:, None]) * 0.5))
    )
    dy = (lat[None] - lat[:, None]) * 111.2
    return np.stack([dx, dy], -1)


def time_basis() -> Tensor:
    return torch.from_numpy(
        np.stack(
            [np.interp(np.arange(1, 19), KNOTS, v) for v in np.eye(len(KNOTS))], 1
        ).astype("f")
    )


def report_history(
    issue: int, data: np.ndarray, *, withhold: bool = True
) -> np.ndarray:
    """Match the right-closed, one-hour-lagged observation bins in training."""
    values = reports.eligible(data, issue * 3600, 27 * 3600)
    history = np.full((1, len(LAGS), N, 3), np.nan, "f")
    for i, site in enumerate(reports.SITES):
        if withhold and HOLD[i]:
            continue
        here = values[values["station"] == site]
        for j, lag in enumerate(LAGS):
            end = (issue - lag) * 3600
            at = here[(here["time"] > end - 3600) & (here["time"] <= end)]
            for k, var in enumerate(("p", "u", "v")):
                if np.isfinite(at[var]).any():
                    history[0, j, i, k] = np.nanmean(at[var])
    return history


def remote_sensing(hours: np.ndarray, pack: dict[str, np.ndarray]) -> np.ndarray:
    """As-of join. Completed packets alone can contribute to past issues."""
    fields = []
    for key, width, stride in EXTRA:
        dst = np.zeros((len(hours), N, width + 2), "f")
        if key in pack:
            times = pack[key + "_times"]
            data = pack[key]
            if data.shape != (len(times), N, width) or np.any(np.diff(times) <= 0):
                raise ValueError("Malformed mooring satellite input")
            index = np.searchsorted(times, hours, side="right") - 1
            if len(times):
                age = hours - times[index.clip(0)]
                good = (index >= 0) & (age >= 0) & (age < stride)
                dst[good, :, :width] = data[index[good]]
                dst[good, :, width] = age[good, None] / stride
                dst[good, :, width + 1] = 1
        fields.append(dst)
    return np.concatenate(fields, axis=-1)


def prepare(history: np.ndarray, hours: np.ndarray, sensor: np.ndarray) -> np.ndarray:
    b = len(hours)
    if (
        history.shape != (b, len(LAGS), N, 3)
        or sensor.shape != (b, N, SENSOR)
        or not np.isfinite(sensor).all()
    ):
        raise ValueError("Misaligned observation history")
    lag = history.transpose(0, 2, 1, 3)
    centered = lag[:, :, :1] - np.array([1013.25, 0.0, 0.0], "f")
    base = centered / np.array([12.0, 9.0, 9.0], "f")
    scale = np.sqrt(np.array(LAGS[1:], "f"))[:, None] * np.array([1.1, 2.6, 2.6], "f")
    delta = (lag[:, :, 1:] - lag[:, :, :1]) / scale
    measured = np.concatenate([base, delta], 2)
    local = np.concatenate(
        [
            np.where(np.isfinite(measured), measured, 0.0).clip(-5, 5),
            np.isfinite(measured),
        ],
        -1,
    ).reshape(b, N, -1)
    annual = hours[:, None] * 2 * np.pi / (24 * 365.2425)
    cycle = hours[:, None] * 2 * np.pi / 24
    lat, lon = cyc.COORDS.T
    clock = np.stack(
        np.broadcast_arrays(
            (lat - 39) / 10,
            (lon + 123) / 10,
            np.sin(annual),
            np.cos(annual),
            np.sin(cycle),
            np.cos(cycle),
        ),
        -1,
    )
    return np.concatenate([local, clock, sensor], -1).astype("f")


class Sharing(nn.Module):
    """Four heads see distance and relative orientation of station pairs."""

    def __init__(self, width: int) -> None:
        super().__init__()
        if width % 4:
            raise ValueError("Expected four heads")
        self.query = nn.Linear(width, 3 * width)
        self.final = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)
        d = distance()
        km = np.linalg.norm(d, axis=-1)
        features = np.concatenate(
            [
                d / (km[..., None] + 50),
                np.log1p(km[..., None] / 100),
                np.eye(N, dtype="f")[..., None],
            ],
            -1,
        )
        self.register_buffer("edges", torch.tensor(features, dtype=torch.float32))
        self.register_buffer(
            "penalty",
            torch.tensor(km)[None]
            / torch.tensor([110.0, 230.0, 490.0, 960.0])[:, None, None],
        )
        self.edge = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        d = z.shape[-1] // 4
        q, k, v = (
            self.query(z).view(len(z), N, 3, 4, d).permute(2, 0, 3, 1, 4).unbind(0)
        )
        weight = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        weight = weight + self.edge(self.edges).permute(2, 0, 1) - self.penalty
        live = mask[:, None, None, :]
        a = torch.softmax(weight.masked_fill(~live, -1.0e4), dim=-1) * live
        summary = (a @ v).transpose(1, 2).reshape_as(z)
        return self.norm(z + self.final(summary))


class Graph(nn.Module):
    def __init__(self, width: int = 64, *, omit_sat: bool = False) -> None:
        super().__init__()
        self.width = width
        self.omit_sat = omit_sat
        self.obs = nn.Sequential(
            nn.Linear(INPUT, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.graph = nn.ModuleList(Sharing(width) for _ in range(2))
        self.future = nn.Sequential(
            nn.Linear(2 * width, width * 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width * 2, len(KNOTS) * 3),
        )
        self.register_buffer("basis", time_basis())
        self.register_buffer("lead", torch.arange(1, 19, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor([12.0, 9.0, 9.0]))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (N, INPUT):
            raise ValueError("Expected measured station predictors")
        if self.omit_sat:
            x = torch.cat([x[..., :-SENSOR], torch.zeros_like(x[..., -SENSOR:])], -1)
        p = x[:, :, :3] * self.scale
        present = x[:, :, 3] > 0.5
        encoded = self.obs(x)
        q = encoded
        for layer in self.graph:
            q = layer(q, present)
        regression = self.future(torch.cat([q, encoded], -1)).reshape(
            len(x), N, len(KNOTS), 3
        )
        raw = self.basis @ regression
        lead = self.lead
        pressure = p[:, :, 0, None] + 1013.25 + raw[..., 0] * torch.sqrt(1 + lead)
        wind = p[:, :, None, 1:] * torch.exp(-lead[:, None] / 8.0) + raw[..., 1:] * 6.0
        return torch.cat([pressure[..., None], wind], -1)


def load(path: Path, device: str = "cpu") -> Graph:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["version"] != VERSION or ck["sites"] != list(reports.SITES):
        raise ValueError("Different site model")
    net = Graph(ck["width"], omit_sat=ck.get("omit_sat", False))
    net.load_state_dict(ck["model"])
    if not all(torch.isfinite(k).all() for k in net.state_dict().values()):
        raise ValueError("Nonfinite graph")
    return net.eval().to(device)


@torch.inference_mode()
def launch(
    net: Graph, issue: int, history: np.ndarray, sensor: np.ndarray
) -> np.ndarray:
    """Missing reports cannot generate artificial station anchors."""
    x = prepare(history, np.array([issue]), sensor)
    estimate = (
        net(torch.from_numpy(x).to(next(net.parameters()).device))[0].cpu().numpy()
    )
    invalid = ~np.isfinite(history[0, 0])
    estimate = np.where(invalid[:, None, :], np.nan, estimate)
    return np.where(invalid[:, None, :1], np.nan, estimate)


def at_issue(
    net: Graph,
    issue: int,
    rows: np.ndarray,
    motion: np.ndarray,
    ir: np.ndarray,
    microwave: np.ndarray,
) -> np.ndarray:
    """Use exactly the as-of image bundle supplied to the control forecast."""
    history = report_history(issue, rows)
    pack = {}
    hours = np.array([issue])
    for img, (kind, _, _) in zip((motion, ir, microwave), EXTRA, strict=True):
        pack[kind] = cyc.sensor_features(img[None], kind)
        pack[kind + "_times"] = hours
    return launch(net, issue, history, remote_sensing(hours, pack))


def sphere(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cartesian coordinates in km to avoid discontinuities across parallels."""
    phi, lam = np.deg2rad(np.asarray([lat, lon], dtype=np.float64))
    return 6371.0 * np.stack(
        [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], -1
    )


def covariance(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    """Unit-variance Gaussian background covariance on chord distances."""
    if length <= 0:
        raise ValueError("Invalid decorrelation scale")
    return np.exp(-0.5 * ((a[:, None] - b[None]) ** 2).sum(-1) / length**2)


def innovations(
    grid, weight: np.ndarray, background: np.ndarray, prediction: np.ndarray
) -> np.ndarray:
    """Analyze station innovations against the already marine-adjusted prior.

    The graph provides *forecasts* at the observation sites. Their assumed
    uncertainty increases with lead. Noise is a variance ratio. Use the
    residual covariance between nearby sites to avoid stacking corrections.
    The compact domain is strictly limited to the ocean mask and F01–18.
    """
    from . import pacific_analysis as pa

    if (
        background.shape != (LEADS + 1, 3, *weight.shape)
        or prediction.shape != (N, LEADS, 3)
        or not np.isfinite(weight).all()
        or np.min(weight) < 0
        or np.max(weight) > 1
        or not np.isfinite(background).all()
    ):
        raise ValueError("Invalid lower boundary")
    output = np.zeros_like(background)
    rows, cols = np.nonzero(weight)
    if not len(rows) or not np.isfinite(prediction).any():
        return output
    lat, lon = grid.latlon()
    where = pa.points(grid, *cyc.COORDS.T)
    station = sphere(*cyc.COORDS.T)
    target = sphere(lat[rows, cols], lon[rows, cols])
    sampled = np.stack([pa.sample(x, where) for x in background[1:]]) + pa.OFFSET
    residual = prediction.transpose(1, 0, 2) - sampled
    residual[:, HOLD] = np.nan
    # Scale down rather than extrapolate far off the edge of the native grid.
    inside = ((where >= 0) & (where <= (np.array(weight.shape) - 1)[:, None])).all(0)
    residual[:, ~inside] = np.nan
    for kind, channels, radius in (("pressure", (0,), 170.0), ("wind", (1, 2), 105.0)):
        cov = covariance(station, station, radius)
        cov_mesh = covariance(target, station, radius)
        # These are hypotheses about spatial representativeness, to be
        # checked on independent mooring locations rather than fit in-sample.
        coeff = np.zeros((N, LEADS, len(channels)), dtype=np.float64)
        for j, component in enumerate(channels):
            for t, delta in enumerate(residual[..., component]):
                valid = np.flatnonzero(np.isfinite(delta))
                if not len(valid):
                    continue
                noise = (
                    (0.12 + 0.35 * t / 17)
                    if kind == "pressure"
                    else (0.32 + 0.6 * t / 17)
                )
                system = cov[np.ix_(valid, valid)] + noise * np.eye(len(valid))
                coeff[valid, t, j] = np.linalg.solve(system, delta[valid].clip(-12, 12))
        update = (cov_mesh @ coeff.reshape(N, -1)).reshape(
            len(rows), LEADS, len(channels)
        )
        for j, component in enumerate(channels):
            output[1:, component, rows, cols] = (
                update[:, :, j].T.clip(-12, 12) * weight[rows, cols]
            )
    return output


def objective_boundary(
    grid, weight: np.ndarray, prior: Tensor, prediction: np.ndarray
) -> Tensor:
    """Leave F00 and every upper-air field unchanged before column integration."""
    from .pacific_analysis import SURFACE

    if prior.ndim != 5 or prior.shape[:3] != (1, LEADS + 1, 27):
        raise ValueError("Expected one marine column")
    increment = innovations(
        grid, weight, prior[0, :, SURFACE].cpu().numpy(), prediction
    )
    corrected = prior.clone()
    corrected[0, :, SURFACE] += prior.new_tensor(increment)
    return corrected
