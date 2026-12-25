"""Verify forecast columns and parcel diagnostics against later in-state launches."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .air import AirBlend
from .archive import catalog
from .calibration import Calibration
from .column_data import COLUMN_DIR, quality
from .columns import MANDATORY, MIDDLE, PRESSURES, Interpolator, linear, surface_anchor
from .compare_columns import FlightLosses
from .coverage import HORIZON, NATIONAL
from .domain import pixel
from .forecast import Forecaster, constrain
from .interpolation import SURFACE_PROJECTION, Analysis
from .layer_calibration import LayerCalibration
from .observations import instant
from .parcels import extended
from .products import ENERGY, LEVELS, rh
from .records import History, Window
from .thermo import diagnostics
from .training import TrainingBudget, parse_date, site_signature
from .verification import mean, station_pixels

LOG = logging.getLogger(__name__)
KEYS = ("temp_c", "dew_c", "u_kt", "v_kt")
GROUPS = ((1, 6), (7, 12), (13, 24), (25, 36), (37, 48)) + (
    ((49, 60),) if NATIONAL else ()
)


def measured(ground: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Exclude diagnostics with incomplete measured layers from the reference."""
    results = diagnostics(ground, levels)
    results.update(extended(ground, levels))
    above = PRESSURES < ground[:, :1]
    enough = (np.isfinite(levels[..., :2]).all(-1) | ~above).all(axis=1)
    for key in ("cape", "cin", "pwat", *ENERGY):
        results[key][~enough] = np.nan
    for i, name in enumerate(KEYS):
        results[name] = levels[:, MIDDLE, i]
    # Score exactly the same pressure surfaces as the maps. An underground
    # surface is missing, including on a preceding flight used as a baseline.
    mandatory = np.where(above[:, MANDATORY, None], levels[:, MANDATORY], np.nan)
    t, d, u, v, z = np.moveaxis(mandatory, -1, 0)
    results.update(
        level_temp_f=t * 1.8 + 32,
        level_wind_kt=np.hypot(u, v),
        level_rh_pct=rh(t, d),
        level_height_m=z,
        level_vector_kt=mandatory[:, :, 2:4],
    )
    return results


def reference(sites: list[dict], first: int, last: int) -> dict[str, np.ndarray]:
    """Place observations on the 00/12 UTC sounding clock. Missing flights stay blank."""
    hours = last // 12 - first // 12 + 1
    ground = np.full((hours, len(sites), 6), np.nan, np.float32)
    levels = np.full((hours, len(sites), len(PRESSURES), 5), np.nan, np.float32)
    for j, site in enumerate(sites):
        with np.load(COLUMN_DIR / (site["id"] + ".npz"), allow_pickle=False) as data:
            t, s, a = data["hours"], data["surface"], data["profiles"]
            subset = (t >= first) & (t <= last) & quality(s, a)
            row = t[subset] // 12 - first // 12
            ground[row, j] = s[subset]
            levels[row, j] = a[subset]
    ok = np.isfinite(ground[..., 0])
    actual = measured(ground[ok], levels[ok])
    output = {}
    for key, value in actual.items():
        item = np.full((*ok.shape, *value.shape[1:]), np.nan, np.float32)
        item[ok] = value
        output[key] = item
    return output


def metrics(
    actual: np.ndarray, predicted: np.ndarray, plain: np.ndarray, previous: np.ndarray
) -> dict:
    good = (
        np.isfinite(actual)
        & np.isfinite(predicted)
        & np.isfinite(plain)
        & np.isfinite(previous)
    )
    n = int(good.sum())
    if n < 2:
        return {"n": n}
    y, f, b, p = (field[good] for field in (actual, predicted, plain, previous))
    corr = np.corrcoef(y, f)[0, 1] if np.ptp(y) > 0 and np.ptp(f) > 0 else None
    return {
        "n": n,
        "mae": mean(abs(f - y)),
        "bias": mean(f - y),
        "linear_mae": mean(abs(b - y)),
        "previous_mae": mean(abs(p - y)),
        "correlation": round(float(corr), 5) if corr is not None else None,
        "observed": mean(y),
        "predicted": mean(f),
    }


def vector_metrics(
    actual: np.ndarray, predicted: np.ndarray, previous: np.ndarray
) -> dict:
    """Mean distance between wind vectors, which includes directional errors."""
    good = (
        np.isfinite(actual).all(-1)
        & np.isfinite(predicted).all(-1)
        & np.isfinite(previous).all(-1)
    )
    n = int(good.sum())
    if n < 2:
        return {"n": n}
    return {
        "n": n,
        "mae": mean(np.linalg.norm(predicted[good] - actual[good], axis=-1)),
        "previous_mae": mean(np.linalg.norm(previous[good] - actual[good], axis=-1)),
    }


def at_launch(
    window: Window,
    leads: np.ndarray,
    model: Forecaster,
    graph: Analysis,
    elevation: np.ndarray,
    calib: Calibration,
    air: AirBlend | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the paired surface and upper maps at the verifying station pixels."""
    t = window.hours
    valid = t[:, None] + leads
    if valid.shape != leads.shape or (valid % 12).any():
        raise ValueError("Expected matched forecast and launch times")
    f, a = model.predict(window, leads)
    if air is not None:
        a = air.predict(window, a)
    s = graph.surface(f.reshape(-1, *f.shape[2:]), valid.ravel(), elevation)
    corrected = calib.apply(constrain(s), leads.ravel(), valid.ravel(), graph.layout)
    index = (window.age[:, None] + leads) // 12 - 1
    profiles = a[np.arange(len(t))[:, None], index]
    upper = np.einsum("ij,bhjlc->bhilc", graph.aloft.toarray(), profiles).reshape(
        -1, 8, 5
    )
    ground = surface_anchor(
        corrected.reshape(-1, corrected.shape[-1]),
        np.tile(graph.elev, leads.size),
        upper,
    )
    return ground, upper


def verify(
    model: Forecaster,
    elevation: np.ndarray,
    calib: Calibration,
    vertical: Interpolator,
    start: int,
    end: int,
    stride: int,
    softness: float = 0.4,
    selection: bool = False,
    air: AirBlend | None = None,
    layers: LayerCalibration | None = None,
    pairs: Path | None = None,
    source: dict | None = None,
) -> dict:
    """Compare skill before and after the learned interpolation, after forecast errors."""
    if any(m["split"] > start for m in model.meta):
        raise ValueError("Training overlaps scoring")
    if not selection and (
        calib.cutoff >= start
        or vertical.cutoff >= start
        or any(m["end"] > start for m in model.meta)
        or (air is not None and air.info["source"]["end"] > start)
        or (layers is not None and layers.info["end"] > start)
    ):
        raise ValueError("Model selection overlaps evaluation")
    sites = catalog()["balloons"]
    ids = np.array([j for j, p in enumerate(sites) if pixel(p["lat"], p["lon"])])
    observed = reference([sites[j] for j in ids], start, end - 1)
    cells = station_pixels(sites, ids)
    graph = Analysis(model.ids, cells, softness=softness)
    series = History.load(start, end - 1)
    # For these level-by-level errors, use only actual mandatory measurements
    # on quality-checked flights. Never score a level filled by interpolation.
    reported = series.upper[:, ids]
    temp, dew, u, v, z = np.moveaxis(reported, -1, 0)
    for name, values in (
        ("level_temp_f", temp * 1.8 + 32),
        ("level_rh_pct", rh(temp, dew)),
        ("level_wind_kt", np.hypot(u, v)),
        ("level_vector_kt", reported[..., 2:4]),
        ("level_height_m", z),
    ):
        observed[name] = np.where(np.isfinite(observed[name]), values, np.nan)
    times = np.arange(start + 48, end - (HORIZON + 24), stride)
    hours = 12 - times[:, None] % 12 + np.arange(0, HORIZON, 12)
    forecasts, raw, last = [], [], []
    budget = TrainingBudget()
    for i in range(0, len(times), 12):
        budget.yield_capacity()
        t = times[i : i + 12]
        leads = hours[i : i + 12]
        valid = t[:, None] + leads
        window = series.inputs(t)
        last.append(t - window.age)
        ground, upper = at_launch(window, leads, model, graph, elevation, calib, air)
        if layers is not None:
            layers.reconcile(
                ground,
                upper,
                np.repeat(valid.ravel(), len(ids)),
                np.repeat(leads.ravel(), len(ids)),
            )
        linear_state = linear(ground, upper)[0]
        improved = vertical.profile(ground, upper, np.repeat(valid.ravel(), len(ids)))
        raw.append(measured(ground, linear_state))
        forecasts.append(measured(ground, improved))
    new = (times[:, None] + hours) // 12 - start // 12
    old = np.broadcast_to(
        (np.concatenate(last) // 12 - start // 12)[:, None], new.shape
    )
    result = {}
    pressure = {}
    losses = FlightLosses() if pairs is not None else None
    for key, actual in observed.items():
        y, persistence = actual[new], actual[old]
        base = np.concatenate([r[key] for r in raw]).reshape(y.shape)
        learned = np.concatenate([r[key] for r in forecasts]).reshape(y.shape)
        if losses is not None:
            if key.startswith("level_"):
                for j, mb in enumerate(LEVELS):
                    losses.add(
                        f"{mb}_{key[6:]}",
                        y[:, :, :, j],
                        learned[:, :, :, j],
                        persistence[:, :, :, j],
                        vector=key == "level_vector_kt",
                    )
            elif key not in KEYS:
                # KEYS pool 15 interpolated levels. Compare the measured
                # mandatory pressure levels separately instead.
                losses.add(key, y, learned, persistence, base)
        for lo, hi in (*GROUPS, (1, HORIZON)):
            keep = (hours >= lo) & (hours <= hi)
            if key.startswith("level_"):
                band = pressure.setdefault(f"{lo}-{hi}", {})
                for j, mb in enumerate(LEVELS):
                    target, forecast, prior = (
                        f[keep][:, :, j] for f in (y, learned, persistence)
                    )
                    if key == "level_vector_kt":
                        entry = vector_metrics(target, forecast, prior)
                    else:
                        entry = metrics(target, forecast, forecast, prior)
                        entry.pop("linear_mae", None)
                    band.setdefault(str(mb), {})[key[6:]] = entry
                continue
            score = metrics(y[keep], learned[keep], base[keep], persistence[keep])
            result.setdefault(f"{lo}-{hi}", {})[key] = score
            if lo == 1 and hi == HORIZON:
                LOG.info("%s %s", key, score)
    report = {
        "first": instant(times[0]).isoformat(),
        "last": instant(times[-1]).isoformat(),
        "starts": len(times),
        "selection": selection,
        "sites": [sites[j]["id"] for j in ids],
        "groups": result,
        "pressure": pressure,
    }
    if source is not None:
        report["source"] = source
    if pairs is not None and losses is not None:
        if source is None:
            raise ValueError("Record the evaluated weights when saving flight pairs")
        losses.save(pairs, times, hours, report)
    return report


if __name__ == "__main__":
    from .release import digest

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="+", type=Path)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--vertical", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--pairs", type=Path, help="Save matched flight losses for a version comparison"
    )
    ap.add_argument("--start", type=parse_date, default="2025-01-01")
    ap.add_argument("--end", type=parse_date, default="2026-01-01")
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--softness", type=float, default=0.4)
    ap.add_argument("--selection", action="store_true")
    ap.add_argument("--air", type=Path, help="Selected upper-air blend")
    ap.add_argument("--layers", type=Path, help="Pressure-level calibration")
    args = ap.parse_args()
    source = {
        "members": [digest(m) for m in args.model],
        "inventory": site_signature(),
        "terrain": digest(args.terrain),
        "calibration": digest(args.calibration),
        "vertical": digest(args.vertical),
        "projection": SURFACE_PROJECTION,
        "softness": args.softness,
        "air": digest(args.air) if args.air else None,
        "layers": digest(args.layers) if args.layers else None,
    }
    report = verify(
        Forecaster(args.model),
        np.load(args.terrain, allow_pickle=False),
        Calibration.load(args.calibration),
        Interpolator.load(args.vertical),
        args.start,
        args.end,
        args.stride,
        args.softness,
        args.selection,
        AirBlend.load(args.air) if args.air else None,
        LayerCalibration.load(args.layers) if args.layers else None,
        pairs=args.pairs,
        source=source,
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
