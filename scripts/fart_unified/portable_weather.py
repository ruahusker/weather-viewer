"""Rebuild one matched forecast at a time from pre-issue material on either host.

The command line only supports development. All inputs to the forecast are
separate from the verification archive. No result is used to select an input.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import echo_satellite, records
from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import forecasts, replay
from scripts.fart_moisture import sequence_run as seq
from scripts.fart_storm import archive, cases, physics, reference, weather
from scripts.fart_unified import (
    arrays,
    atmosphere,
    choices,
    compare,
    features,
    history_maps,
    inputs,
    lagged,
    local,
    satellite,
    sweeps,
    transition_inputs,
)

LOG = logging.getLogger(__name__)


def programs() -> dict:
    forecasts.check(forecasts.SHARP)
    if digest(Path(weather.gen.__file__)) != weather.GEN:
        raise ValueError("The reference generator changed")
    return {
        "code": digest(Path(__file__)),
        "runtime": [str(torch.__version__), str(cv2.__version__), str(np.__version__)],
        "generator": forecasts.PINS[forecasts.SHARP],
        "inputs": list(arrays.CHANNELS),
        "original": cases.REF,
        "source": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                col,
                drivers,
                env,
                ep,
                seq,
                physics,
                weather,
                reference,
                archive,
                cases,
                arrays,
                features,
                atmosphere,
                inputs,
                lagged,
                transition_inputs,
                local,
                sweeps,
                records,
                echo_satellite,
                satellite,
                forecasts,
                weather.gen,
                replay,
            )
        },
    }


def five(area: env.Area, d: drivers.Driver, site: str, h: int) -> tuple:
    """Compute the two original predecessors and three target hours in one pass.

    Preserve the same pressure initialization as weather.sequence and the same
    earlier noise as lagged.history. Do not feed any corrected map back in.
    """
    if h < 13 or h > 58:
        raise ValueError("Need a full three-hour forecast from F13 to F60")
    t = d.issue
    fine, coarse = area.image, area.air

    def start(g: env.Grid) -> np.ndarray:
        return g.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)

    high, low = start(fine), start(coarse)

    def prepare(g: env.Grid, i: int, full: bool = False) -> tuple:
        return g.prepare(
            high if g is fine else low, t, i, d.surface[i], d.raw[i], d.air[i], full
        )

    wind = {
        i: col.flow(ep.pressure(coarse, prepare(coarse, i)))
        for i in (h - 6, h - 3, h - 1, h, h + 1, h + 2)
    }
    flow = np.stack([wind[h + int(j)] for j in ep.OFFSETS])
    random = seq.spin(site, t, flow)
    early = lagged.spin(site, t, flow)
    if not np.array_equal(random.field, early[2]):
        raise ValueError("Predecessor and issue noise disagree")
    noise = [*early]
    wx = []
    prev = prepare(fine, h - 3)[0]
    for i in range(h - 2, h + 3):
        if i == h:
            prev = prepare(fine, h - 1)[0]
        if i > h:
            seq.advect(random, seq.weather_wind(wind[i]))
            noise.append(random.field.copy())
        state = prepare(fine, i, True)
        value = ep.fine(fine, prev, state)
        if not np.array_equal(np.isfinite(value[..., 0]), fine.mask):
            raise ValueError("Different 3 km support")
        value[~fine.mask] = col.EMPTY
        wx.append(value.astype("f2"))
        prev = state[0]
    return np.stack(wx), np.stack(noise), fine.mask.copy()


def observed(root: Path, t: int, info: dict, abi: Path, radar: Path) -> tuple:
    """Read just the four surface hours, issue ABI pair and two earlier scans."""
    source = physics.source(root, t)
    path = drivers.archive(root, t)
    with np.load(path, allow_pickle=False) as z:
        history = records.surface_history(t - 6, t)[[6, 5, 3, 0]].astype("f")
        if int(z["t"]) != t or not np.array_equal(history[0], z["obs"], equal_nan=True):
            raise ValueError("Different pre-issue surface history")
    sky = abi / f"{t}.npz"
    image = inputs.scene(sky, t)
    sites = sorted({s for s, _ in cases.pairs(info, t)})
    scenes = {}
    signals = features.station_signals(history)
    ground = {s: features.surface(signals, s) for s in sites}
    identity = {
        "station": source,
        "reports": hashlib.sha256(history.tobytes()).hexdigest(),
        "abi": digest(sky) if sky.is_file() else "",
        "radar": {},
    }
    for site in sites:
        sweep = radar / str(t) / (site + ".npz")
        if sweep.is_file():
            scenes[site] = local.data_for(sweep, site, t)
        identity["radar"][site] = digest(sweep) if sweep.is_file() else ""
    return identity, image, scenes, ground


def forecast_grid(
    d: atmosphere.Driver,
    sites: np.ndarray,
    hours: np.ndarray,
    ground: dict,
    image: features.Satellite,
    scenes: dict,
) -> np.ndarray:
    """Build the exact weather, surface, satellite and launch radar channel order."""
    out = np.zeros((len(hours), 32, 32, len(arrays.CHANNELS)), dtype="f2")
    if len(sites) != len(hours) or len(set(zip(sites, hours, strict=True))) != len(
        hours
    ):
        raise ValueError("Duplicate or mismatched cases")
    for site in sorted(set(sites.tolist())):
        ids = np.flatnonzero(sites == site)
        contexts = atmosphere.field(d, site, hours[ids].tolist())
        for i in ids:
            h = int(hours[i])
            wx, wind = features.forecast(contexts[h].astype("f2"), site, d.t, h)
            out[i, ..., : len(inputs.CHANNELS)] = np.concatenate(
                (wx, ground[site], image.make(site, wind, h)), axis=-1
            )
            if site in scenes:
                out[i, ..., len(inputs.CHANNELS) :] = local.evidence(*scenes[site], h)
    if not np.isfinite(out).all():
        raise ValueError("Invalid weather features")
    return out


@dataclass
class Issued:
    row: choices.Pair
    dry: np.ndarray
    prior: np.ndarray
    atmospheric: np.ndarray
    wx: np.ndarray
    noise: np.ndarray
    inputs: dict


def matches(original: np.ndarray, replayed: np.ndarray) -> bool:
    """Accept identical underground masks only in RH and pressure motion at 700 hPa."""
    x = original.astype("f2", copy=False)
    return (
        x.shape == replayed.shape
        and x.shape[-1] == len(env.FIELDS)
        and not np.isinf(x).any()
        and np.isfinite(x[..., :10]).all()
        and np.isfinite(x[..., 12:]).all()
        and np.array_equal(x, replayed, equal_nan=True)
    )


@torch.inference_mode()
def generate(
    root: Path,
    t: int,
    info: dict,
    net: replay.Generator,
    abi: Path,
    radar: Path,
    *,
    check: bool = False,
) -> Issued:
    """Pure forecast stage. No access to validation data or radar labels."""
    identity, sky, scans, surface = observed(root, t, info, abi, radar)
    sites, leads, at = archive.order(info, t)
    s = np.repeat(sites, 3)
    h = np.repeat(leads, 3) + np.tile(np.arange(3), len(leads))
    d = drivers.Driver.load(root, t)
    driver = atmosphere.Driver(t, drivers.HOURS, d.obs, d.surface, d.raw, d.air)
    x = forecast_grid(driver, s, h, surface, sky, scans)
    n = len(leads)
    wx = np.empty((n, 5, 128, 128, len(env.FIELDS)), "f2")
    noise = np.empty((n, 5, 128, 128), "f")
    mask = np.empty((n, 128, 128), bool)
    for j, site in enumerate(sites):
        site = str(site)
        if tuple(at[j]) != atmosphere.center(site):
            raise ValueError("Shifted location")
        area = env.Area(atmosphere.weights(), tuple(at[j]))
        lead = int(leads[j])
        wx[j], noise[j], mask[j] = five(area, d, site, lead)
        if check and (j == 0 or j == n - 1 or (j % 25 == 0 and lead >= 15)):
            a, b, c, _ = weather.sequence(area, d, site, lead)
            if (
                not matches(a, wx[j, 2:])
                or not np.array_equal(b, noise[j, 2:])
                or not np.array_equal(c, mask[j])
            ):
                raise ValueError("Mismatch against original replay")
            if lead >= 15:
                a, b, c = lagged.history(driver, site, lead)
                if (
                    not matches(a, wx[j, :3])
                    or not np.array_equal(b, noise[j, :3])
                    or not np.array_equal(c, mask[j])
                ):
                    raise ValueError("Mismatch against reconstructed history")
    if not np.isfinite(noise).all():
        raise ValueError("Incomplete noise")
    start = leads >= 15
    initial = np.full((n, 2, 128, 128), lagged.UNKNOWN, "u1")
    if start.any():
        rain = lagged.predecessors(
            net, t, leads[start], wx[start, :3], noise[start, :3]
        )
        initial[start] = lagged.encode(
            rain, np.broadcast_to(mask[start, None], rain.shape)
        )
    wet, dry = reference.draw(net, wx[:, 2:], noise[:, 2:], mask, t, leads)
    base = wet.reshape(-1, 128, 128)
    visible = np.repeat(mask, 3, axis=0)
    history = transition_inputs.sequence(s, h, initial, lagged.encode(base, visible))
    row = choices.Pair(t, s, h, base, base.copy(), visible, np.empty((len(h), 0), "f"))
    row.validate(base)
    return Issued(
        row,
        dry.reshape(base.shape),
        history,
        x,
        wx[:, 2:].reshape(*base.shape, 14),
        noise[:, 2:].reshape(base.shape),
        identity,
    )


def differences(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> dict:
    """Count threshold mismatches without using any verification outcome."""
    if (
        a.shape != b.shape
        or valid.shape != a.shape
        or valid.dtype != bool
        or not np.any(valid)
    ):
        raise ValueError("Need matched forecasts")
    delta = np.abs(a[valid].astype("f") - b[valid].astype("f"))
    if not np.isfinite(delta).all():
        raise ValueError("Invalid map")
    return {
        "area": len(delta),
        "maximum": float(delta.max()),
        "mean": float(delta.mean()),
        "thresholds": {
            str(t): [
                int(np.sum((a >= t) & valid)),
                int(np.sum((b >= t) & valid)),
                int(np.sum(((a >= t) != (b >= t)) & valid)),
            ]
            for t in (5, 20, 35)
        },
    }


def parity(root: Path, g: str, case: Issued) -> dict:
    """Use recorded controls only for development output reproducibility."""
    ref = history_maps.Forecasts(root, g)
    row = case.row
    s, h, b, dry = ref.ref.load(row.t)
    compare_row, prior = ref.get(row.t)
    if not (
        np.array_equal(s, row.s)
        and np.array_equal(h, row.h)
        and np.array_equal(row.mask, compare_row.mask)
        and np.array_equal(prior == lagged.UNKNOWN, case.prior == lagged.UNKNOWN)
    ):
        raise ValueError("Preflight geography or missingness changed")
    use = prior != lagged.UNKNOWN
    return {
        "input": case.inputs,
        "base": differences(b, row.b, row.mask),
        "reference": compare.CONTROLS[g],
        "lag": history_maps.PRIOR[g],
        "dry": int(np.sum((dry != case.dry) & row.mask)),
        "prior": differences(prior / 4, case.prior / 4, use),
    }


def preflight(root: Path, g: str, offset: int) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    plan = satellite.PLANS[g]
    info = cases.load(root, g, plan)
    issues = sorted(cases.launches(info))
    if not 0 <= offset < len(issues):
        raise ValueError("Invalid launch offset")
    folder = root / "unified" / "portable" / g
    folder.mkdir(parents=True, exist_ok=True)
    m = freeze(folder / "method.json", {**programs(), "plan": plan})
    t = issues[offset]
    start = time.monotonic()
    case = generate(
        root,
        t,
        info,
        replay.Generator("cpu"),
        root / "unified/abi",
        root / "unified/launch",
        check=True,
    )
    result = parity(root, g, case)
    LOG.info(
        "Comparison at %s took %.2fs %s", t, time.monotonic() - start, result["base"]
    )
    return freeze(folder / f"{t}-control.json", {"method": m, "issue": t, **result})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=satellite.PLANS)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    LOG.info("Preflight %s", preflight(a.root, a.group, a.offset))
