"""r37 Pacific initialization on the native 21 km NeuralAtmos grid. Shadow only."""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .pacific_obs import BLIND, eligible

# Motion is a cloud-layer proxy. Never treat cloud drift as a 10 m wind.
# Channel indices are from the 27-variable NeuralAtmos V3 state.
FLOW_LEVELS = ((0, 25), (2, 22), (4, 19), (6, 19))
SURFACE = (0, 3, 4)
OFFSET = np.array([1013.25, 0.0, 0.0])


def ocean_weights(grid) -> np.ndarray:
    """Use the same protected land cells as the maps, tapering at the open boundaries."""
    from . import extended_grid as eg
    from .marine_interpolation import pacific_distance

    protected = np.zeros_like(eg.mask())
    protected[eg.INNER] = eg.core.mask()
    coast = pacific_distance(eg.mask(), eg.terrain(), protected, *eg.grid())
    lat, lon = grid.latlon()
    x, y = eg.transform().transform(lon, lat)
    row = np.floor((eg.TOP - y) / eg.SPACING).astype(int)
    col = np.floor((x - eg.LEFT) / eg.SPACING).astype(int)
    w = map_coordinates(coast, [row, col], order=0, mode="constant", cval=0)
    # The upstream part of the atmospheric grid extends beyond the published map.
    upstream = (lon < -129) & (lon > -145) & (lat > 27) & (lat < 50)
    w = np.where(upstream, 42.0, w)
    taper = np.minimum.reduce(
        [(51 - lat) / 2, (lat - 27) / 2, (lon + 145) / 3, (-116 - lon) / 2]
    )
    return np.clip(w / 30.0, 0, 1) * taper.clip(0, 1)


def flow_nudge(state: np.ndarray, flow: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Bound the innovation per layer, discounting noisy and unsupported motion."""
    from .goes_flow_v1 import decode_conf_u8, decode_uv_u8

    if flow.shape != (9, *state.shape[1:]) or flow.dtype != np.uint8:
        raise ValueError("Unexpected GOES motion grid")
    out = state.copy()
    conf = decode_conf_u8(flow[8])
    for source, target in FLOW_LEVELS:
        uv = decode_uv_u8(flow[source : source + 2])
        valid = np.isfinite(uv).all(0) & (flow[8] > 0)
        quality = np.where(valid, conf, 0)
        den = gaussian_filter(quality, 1.5)
        mean = gaussian_filter(np.nan_to_num(uv) * quality, (0, 1.5, 1.5)) / np.maximum(
            den, 0.01
        )
        innovation = mean - out[target : target + 2]
        gain = (0.18 if target == 19 else 0.30) * weight * np.clip(den / 0.3, 0, 1)
        gain *= valid & (den >= 0.04) & (np.hypot(*innovation) < 32)
        out[target : target + 2] += gain * np.clip(innovation, -16.0, 16.0)
    return out


def points(grid, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    col, row = grid.project(lon, lat)
    return np.array([row, col])


def sample(fields: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.stack(
        [map_coordinates(field, xy, order=1, mode="nearest") for field in fields],
        axis=-1,
    )


def latest(
    reports: np.ndarray, epoch: int, omit: tuple[str, ...] = BLIND
) -> np.ndarray:
    """One recent vector per platform. Remove withheld deployments before any operation."""
    rows = eligible(reports, epoch, age=7200)
    rows = rows[~np.isin(rows["station"], omit)]
    rows = np.sort(rows, order=["time", "received"])[::-1]
    return rows[np.unique(rows["station"], return_index=True)[1]]


def interpolate(
    grid,
    weight: np.ndarray,
    sites: np.ndarray,
    delta: np.ndarray,
    quality: np.ndarray,
    radius: float = 110.0,
) -> np.ndarray:
    """Localized pressure and vector increments in physical units. Missing variables abstain."""
    ii, jj = np.nonzero(weight)
    result = np.zeros((3, *weight.shape), np.float32)
    if not len(sites) or not len(ii):
        return result
    lat, lon = grid.latlon()
    dx = (lon[ii, jj, None] - sites["lon"]) * (
        111.2 * np.cos(np.deg2rad(lat[ii, jj, None]))
    )
    dy = (lat[ii, jj, None] - sites["lat"]) * 111.2
    r2 = (dx**2 + dy**2) / radius**2
    kernel = np.exp(-0.5 * r2) * np.clip((9 - r2) / 3, 0, 1) * quality
    for c in range(3):
        ok = np.isfinite(delta[:, c])
        if ok.any():
            k = kernel[:, ok]
            influence = np.minimum(k.max(1) * 1.25, 1.0)
            result[c, ii, jj] = (
                (k @ delta[ok, c]) * influence * weight[ii, jj] / k.sum(1).clip(0.01)
            )
    return result


def surface_update(
    state: np.ndarray, reports: np.ndarray, grid, weight: np.ndarray, epoch: int
) -> tuple[np.ndarray, dict]:
    """Correct the background where fresh marine observations support a change."""
    rows = latest(reports, epoch)
    xy = points(grid, rows["lat"], rows["lon"])
    bg = sample(state[list(SURFACE)], xy) + OFFSET
    obs = np.stack([rows[key] for key in ("p", "u", "v")], axis=1)
    delta = obs - bg
    delta[np.abs(delta) > np.array([28.0, 30.0, 30.0])] = np.nan
    quality = np.exp(-(epoch - rows["time"]) / 7200.0) * np.where(
        rows["kind"] == "mobile", 0.45, 1.0
    )
    out = state.copy()
    out[list(SURFACE)] += 0.88 * interpolate(grid, weight, rows, delta, quality)
    return out, {
        "moored": int(sum(rows["kind"] == "mooring")),
        "mobile": int(sum(rows["kind"] == "mobile")),
    }


def cycle(
    state: np.ndarray, weight: np.ndarray, issue: int, folder: Path
) -> tuple[np.ndarray, bool]:
    """Use only this candidate's F01 from exactly the previous issue, before new reports."""
    path = folder / f"r37-na3-{issue - 1}.npz"
    if not path.is_file():
        return state.copy(), False
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as file:
            if (
                int(file["issue"]) != issue - 1
                or int(file["valid"]) != issue
                or str(file["version"]) != "r37-1"
            ):
                return state.copy(), False
            prior = file["state"]
    except (OSError, KeyError, ValueError, EOFError, BadZipFile):
        return state.copy(), False
    if prior.shape != state.shape or not np.isfinite(prior).all():
        return state.copy(), False
    # Keep temperature, dewpoint and wet state on the fresh analysis. Do not
    # recycle synthetic reflectivity. Limit propagation of bad pressure or winds.
    out = state.copy()
    for channel in (0, 3, 4, 9, 10, 14, 15, 19, 20, 22, 23, 25, 26):
        limit = 6.0 if channel == 0 else 12.0
        out[channel] += (
            0.35 * weight * np.clip(prior[channel] - state[channel], -limit, limit)
        )
    return out, True


def save_cycle(folder: Path, issue: int, f01: np.ndarray) -> None:
    """Store an atomic, private, versioned analysis prior."""
    if f01.shape != (27, 240, 384) or not np.isfinite(f01).all():
        raise ValueError("Invalid r37 atmospheric prior")
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"r37-na3-{issue}.npz"
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as out:
        np.savez(
            out,
            version="r37-1",
            issue=issue,
            valid=issue + 1,
            state=f01.astype(np.float32),
        )
    tmp.replace(dest)
    for old in folder.glob("r37-na3-*.npz"):
        key = old.stem.split("-")[-1]
        if key.isdecimal() and int(key) < issue - 2:
            old.unlink(missing_ok=True)


def advance(
    core, issue: int, state: np.ndarray, ctx: np.ndarray, hours: int = 18
) -> np.ndarray:
    """Use the deployed FART 21 km equations and weights, using hourly integration."""
    import torch

    if not 1 <= hours <= 18:
        raise ValueError("Pacific candidate supports F01 to F18")
    with torch.inference_mode():
        result = core(
            torch.from_numpy(state[None]),
            torch.from_numpy(ctx[None]),
            torch.tensor([issue]),
            list(range(hours + 1)),
            short_1h_until=18,
        )
    return result[0].cpu().numpy()


def analyze(
    core,
    issue: int,
    state: np.ndarray,
    ctx: np.ndarray,
    flow: np.ndarray,
    reports: np.ndarray,
    folder: Path,
    hours: int = 18,
) -> tuple[np.ndarray, dict]:
    """Cycle, assimilate, then advance. Inputs are native FART analysis arrays."""
    weight = ocean_weights(core.grid)
    first, used = cycle(state, weight, issue, folder)
    nudged = flow_nudge(first, flow, weight)
    corrected, meta = surface_update(nudged, reports, core.grid, weight, issue * 3600)
    traj = advance(core, issue, corrected, ctx, hours)
    if not np.isfinite(traj).all():
        raise ValueError("Invalid Pacific atmospheric rollout")
    save_cycle(folder, issue, traj[1])
    meta.update(
        issue=issue,
        previous_f01=used,
        motion_updates=int(np.count_nonzero(nudged != first)),
        max_pressure_increment=float(np.max(abs(corrected[0] - first[0]))),
    )
    return traj, meta
