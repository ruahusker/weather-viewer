"""Replay the current rain, snow and temperature pathway at daily gauge cells.

Only dates and cell coordinates are supplied to this replay. The full 24
hour verifying totals and observer IDs stay outside the forecast bundles.
As with the radar tile experiments this omits temporary real-time corrections.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import precip
from pipeline.plains.columns import Interpolator, limit_pressure, surface_anchor
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.products import temperatures
from pipeline.plains.qpf_dist import reconstruct_amount_v2
from pipeline.plains.winter import snow_fraction, warmest_k
from pipeline.weather_indices import snow_ratio
from scripts.fart_moisture.bridge import bounds
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import BASE, Frozen, Inputs, sha
from scripts.fart_moisture.points import SiteGrid
from scripts.fart_moisture.rain_calendar import LEADS

LOG = logging.getLogger(__name__)
COLUMNS = (
    "pop",
    "tenth",
    "half",
    "amount",
    "wet_q",
    "tenth_q",
    "half_q",
    "prior",
    "expected",
    "lower_sum",
    "snow",
    "ratio",
)


def weather(
    patch: SiteGrid,
    vertical: Interpolator,
    base: np.ndarray,
    now: int,
    times: np.ndarray,
    surface: np.ndarray,
    anchors: np.ndarray,
    air: np.ndarray,
    compare: bool = False,
) -> np.ndarray:
    """Construct at least the preceding wet-bulb endpoint and all 24 increments."""
    if len(times) != 25 or not np.all(np.diff(times) == 1) or times[-1] not in LEADS:
        raise ValueError("Invalid accumulation window")
    obs = patch.begin(base, now, times, surface, anchors, air)
    n = patch.n
    w = patch.release
    elev = patch.patch.elev[:n]
    output = np.empty((n, 24, len(COLUMNS)), np.float32)
    last = None
    for i, offset in enumerate(times):
        h = int(offset)
        valid = now + h
        core = patch.core(surface[i], h, valid)
        fields = core[:n]
        if h:
            x = patch.env.features(
                np.array([valid]),
                np.array([h]),
                core[None],
                patch.profile(anchors[i])[None],
                obs,
            )[0]
            prior = fields[:, precip.PRIOR]
            response = w.response.apply(h, fields, x)
            fields, tails = w.rain.update(h, response, w.rain.predict(x, prior))
        wet = temperatures(fields, elev)["wet_bulb_2m"]
        frozen = snow_fraction((wet - 32) / 1.8)
        if last is None:
            last = frozen
            continue
        share = (last + frozen) * 0.5
        last = frozen
        upper = patch.profile(air[i])[:n]
        ground = surface_anchor(fields, elev, upper)
        if patch.transition and h > patch.transition[0]:
            start, end, delta = patch.transition
            upper += delta * ((end - h) / (end - start))
            limit_pressure(ground, upper)
        else:
            w.layers.reconcile(ground, upper, np.full(n, valid), np.full(n, h))
        profiles = vertical.profile(ground, upper, np.full(n, valid))
        ratio = snow_ratio(warmest_k(ground, profiles))
        qpf = w.qpf
        dist, depth = qpf.student.predict_dist(x, prior)
        amount = reconstruct_amount_v2(
            dist, depth, qpf.soft_lo, qpf.soft_hi, qpf.scale_factor
        ).clip(0, 8)
        lower_sum = reconstruct_amount_v2(dist, depth, 0, 0, 1)
        output[:, i - 1] = np.column_stack(
            (
                fields[:, 10],
                tails[:, 1],
                tails[:, 2],
                amount,
                dist[:, 0],
                dist[:, 3],
                dist[:, 6],
                (prior[:, 0] * prior[:, 4]).clip(0, 8),
                fields[:, 10] * fields[:, 11],
                lower_sum,
                share,
                ratio,
            )
        )
        if compare and i in (1, 12, 24):
            g, u, (s, r, _) = patch.prepare(
                obs, now, h, surface[i], anchors[i], air[i], True
            )
            for got, ref in ((g, ground), (u, upper), (s, fields), (r, amount)):
                np.testing.assert_array_equal(got, ref)
    if not np.isfinite(output).all() or np.any(output < 0):
        raise ValueError("Invalid rain forecast")
    return output


def daily(root: Path, device: str, batch: int, limit: int, compare: bool) -> None:
    path = root / "selection.json"
    selection = json.loads(path.read_bytes())
    if tuple(selection["end_leads"]) != LEADS or batch not in range(1, 17):
        raise ValueError("Invalid calendar or batch size")
    fingerprint = sha(path)
    folder = root / "weather"
    folder.mkdir(exist_ok=True)
    days = []
    for day in selection["days"]:
        file = folder / f"{day['valid']}.npz"
        if file.is_file():
            with np.load(file, allow_pickle=False) as f:
                if (
                    str(f["sha256"]) != fingerprint
                    or not np.array_equal(f["columns"], COLUMNS)
                    or f["forecast"].shape != (3, len(day["indices"]), 24, len(COLUMNS))
                ):
                    raise ValueError("Previous forecast fingerprint or size mismatch")
            continue
        days.append(day)
    if limit:
        days = days[:limit]
    if not days:
        return
    start = time.monotonic()
    engine = Frozen(device)
    w = Weights()
    vertical = Interpolator.load(BASE / "vertical.npz")
    data = Inputs(
        min(d["valid"] for d in days) - max(LEADS),
        max(d["valid"] for d in days) - min(LEADS),
    )
    for i in range(0, len(days), batch):
        chunk = days[i : i + batch]
        if shutil.disk_usage(folder).free < 16 * 1024**3:
            raise OSError("Insufficient scratch space")
        dates = np.array([d["valid"] for d in chunk])
        sites = [SiteGrid(w, {"rows": d["rows"], "cols": d["cols"]}) for d in chunk]
        samples = [[] for d in chunk]
        for horizon in LEADS:
            hours = dates - horizon
            times = np.arange(horizon - 24, horizon + 1)
            which = np.unique(np.r_[0, times])
            surf, raw, air = engine.predict(data, hours, which)
            windows = data.hist.inputs(hours)
            core_profiles = interpolate_profiles(windows, raw)
            air_profiles = interpolate_profiles(windows, air)
            for row, hour in enumerate(hours):
                init = int(hour)
                left, right = bounds(init)
                if horizon > left:
                    early = air_profiles[row, left].copy()
                    late = np.load(root / "bridge" / f"{init}.npy", allow_pickle=False)
                    for h in range(left + 1, horizon + 1):
                        weight = (h - left) / (right - left)
                        air_profiles[row, h] = early * (1 - weight) + late * weight
                samples[row].append(
                    weather(
                        sites[row],
                        vertical,
                        windows.surface[row : row + 1, 0],
                        init,
                        times,
                        surf[row, -25:],
                        core_profiles[row, times],
                        air_profiles[row, times],
                        compare=compare and row == 0 and i == 0,
                    )
                )
        for d, bundle in zip(chunk, samples, strict=True):
            dest = folder / f"{d['valid']}.npz"
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    forecast=np.stack(bundle),
                    columns=COLUMNS,
                    valid=d["valid"],
                    leads=LEADS,
                    sha256=fingerprint,
                )
            dest.with_suffix(".part").replace(dest)
        LOG.info(
            "%d/%d dates, through %d, %.2f s",
            i + len(chunk),
            len(days),
            dates[-1],
            time.monotonic() - start,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--compare", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    daily(opt.root, opt.device, opt.batch, opt.limit, opt.compare)
