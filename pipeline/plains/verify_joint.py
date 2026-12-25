"""Replay all gridded hours with independent ground and precipitation components.

Score the background forecast separately from externally timed image,
roadside and rolling corrections. Sparse ground reports are selected by
issue time alone. No outcomes are used to select the inputs for an issue.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from . import buoys, feedback, ground, ground_response, immediate, ocean, seasonal
from .archive import catalog
from .calibration import Calibration
from .coverage import HORIZON, NATIONAL
from .evaluation import reliability, weekly_uncertainty
from .forecast import Forecaster, constrain, interpolate_profiles
from .ground_response import Response
from .interpolation import SURFACE_PROJECTION, Analysis
from .local_bias import locations
from .observations import instant
from .precip import DIRECT, GROUPS, PRIOR, Environment, Precipitation, project
from .products import temperatures
from .ranges import COLUMNS as RANGE_COLUMNS
from .ranges import FIELDS as RANGE_FIELDS
from .ranges import P90, Ranges, limits
from .ranges import report as interval_report
from .records import History
from .release import digest
from .surface_response import CHANNELS, NAMES, SurfaceResponse
from .training import TrainingBudget, site_signature
from .verification import binary_scores, display, mean, station_pixels, summary

LOG = logging.getLogger(__name__)


class SurfaceScores:
    """Measure the incremental effect on the same cases as the combined forecast."""

    def __init__(self) -> None:
        self.data = np.zeros((len(GROUPS), len(NAMES), 5), np.float64)

    def add(self, truth: np.ndarray, initial: np.ndarray, changed: np.ndarray) -> None:
        for i, (lo, hi) in enumerate(GROUPS):
            part = slice(lo - 1, hi)
            obs = truth[:, part][..., CHANNELS]
            e0 = obs - initial[:, part, :, : len(NAMES)]
            e1 = obs - changed[:, part, :, : len(NAMES)]
            self.data[i] += np.stack(
                [
                    np.nansum(v, axis=(0, 1, 2), dtype=np.float64)
                    for v in (np.isfinite(obs), abs(e0), abs(e1), e0**2, e1**2)
                ],
                -1,
            )

    def report(self) -> dict:
        result = {}
        for i, (lo, hi) in enumerate(GROUPS):
            row = {}
            for name, (n, a, b, c, d) in zip(NAMES, self.data[i], strict=True):
                if n > 0:
                    row[name] = {
                        "n": int(n),
                        "mae_before": round(a / n, 5),
                        "mae_after": round(b / n, 5),
                        "rmse_before": round(np.sqrt(c / n), 5),
                        "rmse_after": round(np.sqrt(d / n), 5),
                    }
            result[f"{lo}-{hi}"] = row
        return result


def adjust(
    dataset: dict,
    grid: Analysis,
    model: Forecaster,
    cal: Calibration,
    terrain: np.ndarray,
    land: Response,
    water: Precipitation,
    residual: SurfaceResponse | None = None,
    scores: SurfaceScores | None = None,
    uncertainty: Ranges | None = None,
) -> dict[str, np.ndarray]:
    """Reproduce operational calculations in batches on the station cells."""
    starts, leads = dataset["times"], dataset["leads"]
    if not np.array_equal(leads, np.arange(1, HORIZON + 1)):
        raise ValueError("A complete set of hourly forecasts is required")
    series = History.load(int(starts[0]) - 48, int(starts[-1]))
    fields = dataset["pred"]
    n = len(dataset["ids"])
    if uncertainty:
        dataset["distances"] = np.empty((*fields.shape[:-1], 2, 3), np.float32)
    out = {name: np.empty(fields.shape[:-1], np.float32) for name in water.info["products"]}
    env = Environment(grid.layout.points)
    budget = TrainingBudget()
    for j in range(0, len(starts), 8):
        budget.yield_capacity()
        part = slice(j, j + 8)
        times = starts[part]
        valid = times[:, None] + leads
        window = series.inputs(times)
        current, profiles = model.predict(window, np.array([0]))
        init = grid.surface(current[:, 0], times, terrain)
        init = cal.apply(constrain(init), 0, times, grid.layout)
        base = cal.apply(fields[part], leads, valid, grid.layout)
        if uncertainty:
            # Model inputs precede ground, offshore and recent error corrections.
            # Set the actual bounds around the final surface forecasts below.
            points = np.tile(grid.layout.points, (len(times) * len(leads), 1))
            distances = uncertainty.predict(
                np.repeat(valid.ravel(), n),
                np.tile(np.repeat(leads, n), len(times)),
                points,
                np.repeat(init[:, None, :, :9], len(leads), axis=1).reshape(-1, 9),
                base.reshape(-1, 18),
            )
            dataset["distances"][part] = distances.reshape(len(times), len(leads), n, 2, 3)
        adjusted = fields[part]
        adjusted[:] = base
        if land.gain.any():
            raw = ground.fetch_hours(times)
            for i, t in enumerate(times):
                raw[i] = ground.thin(raw[i], t, "sparse")
            patches = ground_response.project(grid.layout.points, raw)
            for i, h in enumerate(leads):
                adjusted[:, i] = land.apply(times, h, base[:, i], init, patches)
        if water.weights.any() or out or residual:
            aloft = interpolate_profiles(window, profiles)[:, leads]
            samples = valid.size
            levels = project(grid.aloft, aloft.reshape(samples, aloft.shape[2], -1))
            x = env.features(
                valid.ravel(),
                np.tile(leads, len(times)),
                base.reshape(samples, n, -1),
                levels.reshape(samples, n, 8, 5),
                env.initial(window.surface[:, 0]).repeat(len(leads), 0),
            )
            y = water.predict(x.reshape(-1, x.shape[-1]), base[..., PRIOR].reshape(-1, len(PRIOR)))
            lead = np.tile(np.repeat(leads, n), len(times))
            if residual:
                after = residual.apply(lead, adjusted.reshape(-1, 18), x.reshape(-1, x.shape[-1]))
                if scores is not None:
                    scores.add(dataset["obs"][part], adjusted, after.reshape(adjusted.shape))
                adjusted[:] = after.reshape(adjusted.shape)
            weather, prob = water.update(lead, adjusted.reshape(-1, 18), y)
            adjusted[:] = weather.reshape(adjusted.shape)
            for i, key in enumerate(DIRECT):
                if key in out:
                    out[key][part] = prob[:, i].reshape(*valid.shape, n)
        if not np.isfinite(adjusted).all():
            raise ValueError("Non-finite combined output")
        if j % 128 == 0:
            LOG.info("Verified %d/%d starts", j, len(starts))
    dataset["temperature_events"] = cal.temperature_events(fields, leads)
    return out


def score_ranges(dataset: dict, result: dict, model: Ranges) -> None:
    """Use identical station pairs for the new and previous temperature intervals."""
    distances = dataset.pop("distances")
    for i, lead in enumerate(dataset["leads"]):
        forecast = dataset["pred"][:, i]
        bounds = limits(forecast, distances[:, i])
        row = result["by_hour"][str(lead)]
        row["ranges"] = {}
        for j, (name, column) in enumerate(zip(RANGE_FIELDS, RANGE_COLUMNS, strict=True)):
            if not model.gain[j]:
                continue
            truth = dataset["obs"][:, i, :, column]
            paired = np.isfinite(dataset["init"][:, :, column]) & np.isfinite(truth)
            reference = None
            if j == 0:
                old = P90 * forecast[..., 9][paired]
                temp = forecast[..., 0][paired]
                reference = temp - old, temp + old
            data = interval_report(
                bounds[..., 0, j][paired], bounds[..., 1, j][paired], truth[paired], reference
            )
            if not data["n"]:
                raise ValueError(f"Missing {name} interval observations at hour {lead}")
            row["ranges"][name] = data
            if j == 0:
                row["temp_f"]["p10_p90_coverage"] = data["coverage"]
    result["method"]["ranges"] = (
        "Central 80% ranges on matched station pairs after the surface corrections in this table. "
        "The interval score adds ten times the distance outside either bound to the width."
    )


def score_temperatures(dataset: dict, result: dict, grid: Analysis) -> None:
    """Verify derived indices using the same formula at the station and on its grid cell."""
    sites = catalog()["surface"]
    z = np.array([sites[j]["z"] for j in dataset["ids"]], dtype=np.float32)
    reference = temperatures(dataset["init"], z)
    for i, h in enumerate(dataset["leads"]):
        row = result["by_hour"][str(h)]
        forecast = temperatures(dataset["pred"][:, i], grid.elev)
        observed = temperatures(dataset["obs"][:, i], z)
        for name, target in observed.items():
            err = forecast[name] - target
            keep = np.isfinite(err) & np.isfinite(reference[name])
            row[name] = {
                "n": int(np.isfinite(err).sum()),
                "mae": mean(np.abs(err)),
                "bias": mean(err),
                "pairs": int(keep.sum()),
                "paired_mae": mean(np.abs(err[keep])),
                "persistence": mean(np.abs((reference[name] - target)[keep])),
            }
    result["method"]["temperature_indices"] = (
        "Wet bulb and feels-like in degrees F and relative humidity in percentage points. "
        "Targets calculated from later station reports, with the initial report as the paired reference."
    )


def score_events(dataset: dict, result: dict, extra: dict, start: int, end: int) -> None:
    """Add threshold and reference skill to each lead. No rate estimates enter inference."""
    table = seasonal.rates(start, end, dataset["ids"])
    result["method"]["seasonal"] = (
        f"Station rates using {instant(start).date()} to {instant(end - 1).date()} by month and three-hour UTC bin, "
        "shrunk toward the same regional period. Paired Brier skill with weekly bootstrap intervals."
    )
    for i, h in enumerate(dataset["leads"]):
        row = result["by_hour"][str(h)]
        values = dataset["pred"][:, i]
        forecasts = {
            key: values[..., k]
            for key, k in (
                ("pop", 10),
                ("snow", 12),
                ("thunder", 13),
                ("low_ceiling", 14),
                ("low_visibility", 15),
                ("wind30", 16),
            )
        }
        forecasts.update({key: val[:, i] for key, val in extra.items()})
        forecasts["prob_freeze"] = dataset["temperature_events"][:, i, :, 0]
        forecasts["prob_heat"] = dataset["temperature_events"][:, i, :, 1]
        times = dataset["times"] + h
        slot = seasonal.slot(times)
        for key, p in forecasts.items():
            obs = seasonal.observed(dataset["obs"][:, i], key)
            if key in extra:
                row[key] = binary_scores(p, obs)
                row[key]["reliability"] = reliability(p, obs)
            row[key]["seasonal"] = seasonal.skill(times, obs, p, table[key][slot])


def recent_errors(
    data: dict, grid: Analysis, model: immediate.Immediate, folder: Path, development: bool
) -> dict:
    """Use the same innovation history, projection, constraints and interpolation as live."""
    from .reforecast import Replay
    from .train_immediate import cases

    replay = Replay(folder, independent=not development)
    prior = model.info["selection"]
    for key in ("inventory", "members", "terrain", "softness", "projection", "calibration", "ids"):
        if replay.meta[key] != prior[key]:
            raise ValueError("Different replay for recent error adjustments")
    starts = data["times"]
    picks = np.flatnonzero(data["leads"] < immediate.END)
    leads = data["leads"][picks]
    before = data["pred"][:, : len(leads), :, :7].copy()
    available = 0
    for ids, x, _ in cases(replay, starts, targets=False):
        available += int(np.any(x, axis=(1, 2, 3)).sum())
        knots = model.predict(x)
        shifts = immediate.project(immediate.expand(knots, leads), grid.layout.weights)
        data["pred"][ids, : len(leads)] = immediate.apply(data["pred"][ids, : len(leads)], shifts)
    groups = {}
    for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 12), (13, 18), (19, 26)):
        rows = slice(lo - 1, hi)
        times = (starts[:, None] + leads[rows]).ravel()
        entry = {"starts": len(starts), "available": available}
        for col, key in zip(feedback.LINEAR, feedback.LABELS):
            a, b, y = [
                v[:, rows, :, col].reshape(len(times), -1).astype(np.float32)
                for v in (before, data["pred"], data["obs"])
            ]
            band = weekly_uncertainty(times, b, a, a, y)
            entry[key] = {
                "n": int(np.isfinite(y).sum()),
                "before": round(float(np.nanmean(abs(a - y), dtype=np.float64)), 5),
                "after": round(float(np.nanmean(abs(b - y), dtype=np.float64)), 5),
                "savings95": band.get("improvement_vs_persistence"),
            }
        groups[f"{lo}-{hi}"] = entry
    return groups


def offshore(data: dict, grid: Analysis, model: ocean.Marine) -> dict:
    """Apply in the same order as publication. Check the increment at all issued cells with reports."""
    starts, leads = data["times"], data["leads"]
    begin = int(starts.min() - buoys.SPAN)
    raw = buoys.history(begin, int(starts.max()))
    x, available = model.design(raw, begin, starts)
    shifts = model.gain * model.predict(x, leads)
    spatial = ocean.spatial(grid.layout.points, model.centers)
    before = data["pred"][..., 0].copy()
    for j in np.flatnonzero(leads > 24):
        data["pred"][:, j] = ocean.apply(data["pred"][:, j], shifts[:, j] @ spatial.T)
    after = data["pred"][..., 0]
    actual = data["obs"][..., 0]
    groups = {}
    for lo, hi in ((25, 36), (37, 48), *(((49, 60),) if NATIONAL else ()), (HORIZON, HORIZON)):
        take = (leads >= lo) & (leads <= hi)
        times = (starts[:, None] + leads[take]).ravel()
        a, b, y = [v[:, take].reshape(len(times), -1) for v in (before, after, actual)]
        band = weekly_uncertainty(times, b, a, a, y)
        groups[f"{lo}-{hi}"] = {
            "n": int(np.isfinite(y).sum()),
            "available": int(available.sum()),
            "starts": len(starts),
            "before": round(float(np.nanmean(abs(a - y), dtype=np.float64)), 5),
            "after": round(float(np.nanmean(abs(b - y), dtype=np.float64)), 5),
            "savings95": band.get("improvement_vs_persistence"),
        }
    return groups


def run(
    sample: Path,
    members: list[Path],
    terrain: Path,
    calibration: Path,
    response: Path,
    precip: Path,
    out: Path,
    development: bool = False,
    residual: Path | None = None,
    marine: Path | None = None,
    recent: Path | None = None,
    replay: Path | None = None,
    ranges: Path | None = None,
    pairs: Path | None = None,
) -> None:
    with np.load(sample, allow_pickle=False) as src:
        data = dict(src)
    meta = json.loads(str(data.pop("source")))
    cal = Calibration.load(calibration)
    model = Forecaster(members)
    land, water = Response.load(response), Precipitation.load(precip)
    correction = SurfaceResponse.load(residual) if residual else None
    marine_model = ocean.Marine.load(marine) if marine else None
    recent_model = immediate.Immediate.load(recent) if recent else None
    uncertainty = Ranges.load(ranges) if ranges else None
    if uncertainty and not uncertainty.products():
        uncertainty = None
    if recent_model and not replay:
        raise ValueError("Need the time-matched replay for recent error verification")
    first, last = int(data["times"].min()), int(data["times"].max())
    source = {
        "members": [digest(p) for p in members],
        "inventory": site_signature(),
        "terrain": digest(terrain),
        "softness": meta["softness"],
        "projection": SURFACE_PROJECTION,
    }
    if (
        any(meta[k] != v for k, v in source.items())
        or first < meta["start"] + 48
        or last + HORIZON >= meta["end"]
    ):
        raise ValueError("Core sample is for a different configuration or period")
    source["calibration"] = digest(calibration)
    for component in (land, water, correction, marine_model, recent_model, uncertainty):
        if component is None:
            continue
        prior = component.info["selection"]
        if any(prior[k] != v for k, v in source.items()) or (not development and prior["end"] > first):
            raise ValueError("Overlapping or mismatched component selection")
    if cal.cutoff >= first or any(m["end"] > first for m in model.meta):
        raise ValueError("Overlapping forecast training")
    ids, _ = locations()
    if not np.array_equal(ids, data["ids"]):
        raise ValueError("Mismatched station order")
    source.update(ground=digest(response), precip=digest(precip))
    coords = station_pixels(catalog()["surface"], ids)
    grid = Analysis(model.ids, coords, softness=meta["softness"])
    scores = SurfaceScores()
    extra = adjust(
        data,
        grid,
        model,
        cal,
        np.load(terrain, allow_pickle=False),
        land,
        water,
        correction,
        scores,
        uncertainty,
    )
    if recent_model and recent_model.gain.any():
        source["immediate"] = digest(recent)
        recent_scores = recent_errors(data, grid, recent_model, replay, development)
    if marine_model and marine_model.gain:
        source["ocean"] = digest(marine)
        buoy_scores = offshore(data, grid, marine_model)
    if "immediate" in source or "ocean" in source:
        data["temperature_events"] = cal.temperature_events(data["pred"], data["leads"])
    result = summary(data)
    result["development"] = development
    result["source"] = source
    if uncertainty:
        source["ranges"] = digest(ranges)
        result["ranges"] = {
            "model": source["ranges"],
            "products": uncertainty.products(),
            "first": first,
            "end": last + HORIZON + 1,
        }
        score_ranges(data, result, uncertainty)
    if "immediate" in source:
        result["immediate"] = {
            "model": source["immediate"],
            "groups": recent_scores,
            "first": first,
            "end": last + HORIZON + 1,
        }
    if "ocean" in source:
        result["ocean"] = {
            "model": source["ocean"],
            "groups": buoy_scores,
            "first": first,
            "end": last + HORIZON + 1,
        }
    if correction and correction.gain.any():
        source["residual"] = digest(residual)
        result["residual"] = {
            "model": source["residual"],
            "first": first,
            "end": last + HORIZON + 1,
            "groups": scores.report(),
            "weights": correction.gain.tolist(),
            "fields": list(NAMES),
        }
    result["method"]["surface"] = (
        "Station cells with precipitation and sparse ground components. Before radar, satellite, "
        "roadside and rolling corrections and before display rounding. See separate checks for those steps."
    )
    score_temperatures(data, result, grid)
    score_events(
        data, result, extra, max(m["start"] for m in model.meta), min(m["split"] for m in model.meta)
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    if pairs:
        from .compare_versions import save_losses

        data["source"] = json.dumps(source)
        save_losses(data, pairs)
    display(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sample", type=Path)
    ap.add_argument("members", nargs="+", type=Path)
    ap.add_argument("--residual", type=Path)
    ap.add_argument("--marine", type=Path)
    ap.add_argument("--recent", type=Path)
    ap.add_argument("--ranges", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--pairs", type=Path, help="Save matched-case loss totals for model comparisons")
    for name in ("terrain", "calibration", "precip", "response", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument(
        "--development", action="store_true", help="Permit component selection period in a preview"
    )
    run(**vars(ap.parse_args()))
