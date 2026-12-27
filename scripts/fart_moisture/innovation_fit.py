"""Estimate how much an earlier FART miss can inform the next forecast.

No intercept. Zero innovations and zero revisions must leave the forecast
unchanged. Learn uncentered ridge regressions only against valid, time-matched
observations in 2020–24. Report uncertainty by independent time blocks later.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.records import coordinates
from scripts.fart_moisture import barometer_samples as archive
from scripts.fart_moisture import innovation_input as source
from scripts.fart_moisture import innovation_predictors as ip
from scripts.fart_moisture import pressure_fit as fit
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
ITEMS = {"temp": 0, "dew": 1, "u": 2, "v": 3, "pressure": 4}
CAP = {"temp": 3.5, "dew": 3.5, "u": 3.0, "v": 3.0, "pressure": 2.5}
RIDGE = (0.04, 0.45, 2.4)
FAMILIES = {
    "local": "launch",
    "tendency": "launch trend",
    "broad": "wide",
    "regional": "launch trend wide",
    "large": "domain",
    "upwind": "shift",
    "flow": "launch trend wide shift",
    "revision": "forecast",
    "change": "launch trend wide shift forecast",
    "global": "launch trend wide shift domain forecast",
    "air": "launch trend wide shift domain forecast air",
    "scaled": "launch trend wide shift domain forecast air hour",
}


def identity() -> dict:
    return {
        p.name: sha(p)
        for p in (
            Path(module.__file__)
            for module in (
                archive,
                source,
                ip,
                fit,
                ip.dyn,
                source.pressure_offsets,
                source.forecasts,
            )
        )
    } | {"innovation_fit.py": sha(Path(__file__))}


def mask(names: list[str], method: str) -> np.ndarray:
    groups = FAMILIES[method].split()
    keep = np.asarray([k.split("_", 1)[0] in groups for k in names])
    if not np.any(keep):
        raise ValueError("Missing predictor group")
    return keep


def weights(reg: fit.Normal, keep: np.ndarray, ridge: float) -> np.ndarray:
    if reg.n <= len(reg.sx) or ridge <= 0 or not np.any(keep):
        raise ValueError("Insufficient station statistics or ridge")
    covariance = reg.xx[np.ix_(keep, keep)] / reg.n
    response = reg.xy[keep] / reg.n
    scale = np.sqrt(np.diag(covariance).clip(1e-8))
    m = covariance / scale[:, None] / scale + ridge * np.eye(len(scale))
    out = np.zeros(len(keep))
    out[keep] = np.linalg.solve(m, response / scale) / scale
    if not np.isfinite(out).all():
        raise ValueError("Invalid station fit")
    return out


def batches(root: Path, year: int, field: str, ops: ip.Context):
    col = ITEMS[field]
    slot = source.pressure_offsets.PREDICTORS[col]
    current = archive.read(root, year)
    ground = archive.reports(year, current.valid, current.ids[current.home])[..., slot]
    prediction = current.values[:, -1, :, slot][:, current.home]
    for sl, h in source.slices(root, year, current):
        x, names = ops.matrix(h, col)
        yield h, x[:, current.home], names, ground[sl] - prediction[sl], current.home


def fit_recipe(
    root: Path, field: str, ops: ip.Context, years: tuple = tuple(range(2020, 2025))
) -> dict:
    if (
        not years
        or list(years) != sorted(set(years))
        or any(y not in range(2020, 2025) for y in years)
    ):
        raise ValueError("Only historical training years")
    start = time.monotonic()
    reg = None
    previous = {}
    ordered = None
    for year in years:
        for _, x, names, y, _ in batches(root, year, field, ops):
            if reg is None:
                reg = fit.Normal.empty(len(names))
                ordered = names
            if ordered != names:
                raise ValueError("Predictor order changed")
            reg.add(x, y)
        previous[str(year)] = {
            f.name: sha(f)
            for f in sorted((root / "pressure" / "previous" / str(year)).glob("p*.npz"))
        }
        LOG.info(
            "%s through %d, %d reports in %.1fs",
            field,
            year,
            reg.n,
            time.monotonic() - start,
        )
    return {
        "field": field,
        "cap": CAP[field],
        "order": ordered,
        "code": identity(),
        "reports": reg.n,
        "cross_clip": 18.0,
        "years": list(years),
        "previous": previous,
        "current": {str(y): archive.TRAINING[y] for y in years},
        "models": {
            mode + "_" + str(r): weights(reg, mask(ordered, mode), r).tolist()
            for mode in FAMILIES
            for r in RIDGE
        },
    }


def evaluate(root: Path, ops: ip.Context, recipe: dict, output: Path) -> None:
    if (
        recipe["years"] != list(range(2020, 2025))
        or identity() != recipe["code"]
        or output.exists()
        or recipe["cap"] != CAP[recipe["field"]]
    ):
        raise ValueError("A new 2025 evaluation requires the full unchanged fit")
    field = recipe["field"]
    models = recipe["models"]
    labels = ["core", *models]
    coefficients = np.asarray(list(models.values()), dtype="f").T.copy()
    rows = []
    start = time.monotonic()
    times = []
    for h, x, names, y, home in batches(root, 2025, field, ops):
        if names != recipe["order"]:
            raise ValueError("Unexpected predictors")
        correction = (x @ coefficients).clip(-CAP[field], CAP[field])
        err = np.concatenate([-y[..., None], correction - y[..., None]], axis=-1)
        if not np.array_equal(np.isfinite(err).all(-1), np.isfinite(y)):
            raise ValueError("Unequal support")
        outcomes = np.stack(
            [
                np.isfinite(err).sum(1),
                np.nansum(err, axis=1, dtype=float),
                np.nansum(abs(err), axis=1, dtype=float),
                np.nansum(err**2, axis=1, dtype=float),
            ],
            axis=-1,
        )
        # Conditioning variable is the six-hour change already observed at issue.
        p = h.reports[:, 1, :, 4][:, home] - h.reports[:, 0, :, 4][:, home]
        change = np.nanmean(p.clip(-25, 25), axis=1)
        times.append(np.stack([h.issue, h.lead, change]))
        rows.append(outcomes)
        if len(rows) % 20 == 0:
            LOG.info(
                "Scored %s batch %d at %.1fs",
                field,
                len(rows),
                time.monotonic() - start,
            )
    issue, lead, change = np.concatenate(times, axis=1)
    with output.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            stats=np.concatenate(rows),
            names=labels,
            issue=issue.astype("i8"),
            lead=lead.astype("i8"),
            valid=(issue + lead).astype("i8"),
            change=change,
            fit=json.dumps(recipe, allow_nan=False),
            observed=archive.TRAINING[2025],
            older=json.dumps(
                {
                    p.name: sha(p)
                    for p in sorted((root / "pressure/previous/2025").glob("p*.npz"))
                }
            ),
        )
    output.with_suffix(".part").replace(output)
    LOG.info("Verified %s %s", output, sha(output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("field", choices=ITEMS)
    p.add_argument("fit", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--through", type=int, choices=range(2020, 2025), default=2024)
    args = p.parse_args()
    ids, _ = archive.history.stations()
    ops = ip.Context(coordinates(catalog()["surface"])[ids])
    if args.output is None:
        if args.fit.exists():
            raise FileExistsError(args.fit)
        recipe = fit_recipe(
            args.root, args.field, ops, tuple(range(2020, args.through + 1))
        )
        write(args.fit, recipe)
        LOG.info("Saved %s %s", args.fit, sha(args.fit))
    else:
        recipe = json.loads(args.fit.read_bytes())
        if recipe["field"] != args.field:
            raise ValueError("Forecast variable changed")
        evaluate(args.root, ops, recipe, args.output)
