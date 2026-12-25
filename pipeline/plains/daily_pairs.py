"""Pair the model's 24 h forecast trajectories with direct daily measurements."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .coverage import HORIZON, NATIONAL
from .daily import VERSION, hourly, summarize
from .daily_reports import reports
from .domain import WIDTH
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import SURFACE_PROJECTION, Analysis
from .observations import instant
from .records import History
from .release import digest
from .training import TrainingBudget, parse_date, site_signature

LEADS = tuple(range(24, HORIZON + 1, 6))
LOG = logging.getLogger(__name__)
BLOCK = 28 * 24
COLUMNS = summarize(np.zeros((24, 1, 18), dtype=np.float32), 24).shape[1]
PAIRS = np.dtype(
    [
        ("end", "<i8"),
        ("lead", "i1"),
        ("cell", "<i4"),
        ("coop", "?"),
        ("water", "<f4"),
        ("snow", "<f4"),
        ("expected", "<f4"),
        ("x", "<f2", (COLUMNS,)),
    ]
)


def forecast(
    grid: Analysis,
    surface: np.ndarray,
    layers: np.ndarray,
    calibration: Calibration,
    terrain: np.ndarray,
    valid: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match the publisher's spatial interpolation and trailing window exactly."""
    leads = np.arange(h - 23, h + 1)
    data = grid.surface(surface[leads], valid - h + leads, terrain)
    adjusted = calibration.apply(
        constrain(data), leads, valid - h + leads, grid.layout if calibration.spatial else None
    )
    # The daily guidance uses only the first three pressure levels.
    upper = layers[leads, :, :3, :]
    view = grid.aloft @ upper.transpose(1, 0, 2, 3).reshape(upper.shape[1], -1)
    view = view.reshape(len(grid.elev), 24, 3, 5).transpose(1, 0, 2, 3)
    values = hourly(adjusted, view, grid.elev)
    return summarize(values, h), values[:, :, 0].sum(0)


def sample_rows(obs: np.ndarray, first: int) -> np.ndarray:
    """Uniform probability sample of reports, independent of the measured values.

    Stagger four issue times per UTC day to share 24 h trajectories across
    lead times. Thin sites uniformly within these times to bound national
    training storage and retain the same sampling design for verification.
    """
    rng = np.random.default_rng(7229 + first)
    day, index = np.unique(obs["valid"] // 24, return_inverse=True)
    residue = rng.integers(0, 6, size=len(day))[index]
    return np.flatnonzero((obs["valid"] % 6 == residue) & (rng.random(len(obs)) < 0.2))


def replay(
    path: Path,
    first: int,
    last: int,
    model: Forecaster,
    calibration: Calibration,
    terrain: np.ndarray,
    softness: float,
    leads: tuple[int, ...],
    budget: TrainingBudget,
) -> None:
    volunteer, coop = reports(first, last), reports(first, last, True)
    obs = np.concatenate((volunteer, coop))
    included = sample_rows(obs, first) if NATIONAL else np.arange(len(obs))
    order = included[np.argsort(obs["valid"][included], kind="stable")]
    obs = obs[order]
    is_coop = order >= len(volunteer)
    # Missing wet-day SNOW entries are common on the volunteer forms.
    # Train and verify snow on explicitly recorded cooperative amounts only.
    obs["snow"][~is_coop] = np.nan
    cells, ids = np.unique(obs["y"].astype(int) * WIDTH + obs["x"], return_inverse=True)
    analysis = Analysis(model.ids, np.divmod(cells, WIDTH), softness=softness)
    if calibration.spatial:
        # Every reporting subset reuses these spatial weights.
        analysis.layout.prepare(calibration.spatial)
    series = History.load(first - max(leads) - 48, last - 1)
    data = np.empty((len(leads), len(obs)), dtype=PAIRS)
    times, positions = np.unique(obs["valid"], return_index=True)
    # Most launches verify at more than one reporting hour. Reuse the
    # full hourly prediction, bounding the cache to the active 24-hour span.
    starts = np.unique(times[:, None] - np.array(leads))
    head = 0
    cache = {}
    for j, valid in enumerate(times):
        budget.yield_capacity()
        cache = {t: pair for t, pair in cache.items() if t >= valid - max(leads)}
        while head < len(starts) and starts[head] <= valid - min(leads):
            issues = starts[head : head + 6]
            window = series.inputs(issues)
            surface, upper = model.predict(window)
            profiles = interpolate_profiles(window, upper)
            for idx, stamp in enumerate(issues):
                cache[stamp] = surface[idx], profiles[idx]
            head += len(issues)
        group = slice(positions[j], positions[j + 1] if j + 1 < len(times) else None)
        subset, inverse = np.unique(ids[group], return_inverse=True)
        grid = analysis.subset(subset)
        part = data[:, group]
        for i, h in enumerate(leads):
            features, expected = forecast(grid, *cache[valid - h], calibration, terrain, valid, h)
            part[i]["x"] = features[inverse]
            part[i]["lead"] = h
            part[i]["expected"] = expected[inverse]
        part["end"] = valid
        part["cell"] = cells[ids[group]]
        part["coop"] = is_coop[group]
        part["water"] = obs["water"][group]
        part["snow"] = obs["snow"][group]
    if not np.isfinite(data["x"]).all():
        raise ValueError("Invalid hourly inputs for daily distribution")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f, data.ravel(), allow_pickle=False)
    tmp.replace(path)
    LOG.info(
        "Paired %s through %s inclusive with %d cases",
        instant(first).date(),
        instant(last - 1).date(),
        data.size,
    )


def generate(
    folder: Path,
    members: list[Path],
    calibration: Path,
    terrain: Path,
    start: int,
    end: int,
    softness: float = 0.40,
    selection: bool = False,
    leads: tuple = LEADS,
) -> None:
    model = Forecaster(members)
    correction = Calibration.load(calibration)
    elevation = np.load(terrain, allow_pickle=False)
    trained_until = max([correction.cutoff + 1, *(m["end"] for m in model.meta)])
    if (not selection and start < trained_until) or any(m["split"] > start for m in model.meta):
        raise ValueError("Ineligible forecast training dates")
    if end - start <= HORIZON or min(leads) < 24 or max(leads) > HORIZON:
        raise ValueError("Invalid daily forecast window")
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": VERSION,
        "start": start,
        "end": end,
        "leads": list(leads),
        "inventory": site_signature(),
        "members": [digest(p) for p in members],
        "calibration": digest(calibration),
        "terrain": digest(terrain),
        "selection": selection,
        "softness": softness,
        "projection": SURFACE_PROJECTION,
        "trained_until": trained_until,
        "gauge_qc": [m.get("gauge_qc") for m in model.meta],
    }
    if NATIONAL:
        meta["sampling"] = "utc-6-random-20pct-v1"
    manifest = folder / "cases.json"
    if manifest.exists() and meta != json.loads(manifest.read_text()):
        raise ValueError("Existing daily replay differs")
    manifest.write_text(json.dumps(meta))
    budget = TrainingBudget()
    for offset in range(start + HORIZON, end, BLOCK):
        path = folder / f"{offset}.npy"
        if not path.exists():
            replay(
                path,
                offset,
                min(offset + BLOCK, end),
                model,
                correction,
                elevation,
                softness,
                leads,
                budget,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("members", nargs="+", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--start", type=parse_date, required=True)
    ap.add_argument("--end", type=parse_date, required=True)
    ap.add_argument("--softness", type=float, default=0.40)
    ap.add_argument("--selection", action="store_true")
    generate(**vars(ap.parse_args()))
