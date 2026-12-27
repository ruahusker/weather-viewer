"""Separate timing information from predicted coverage on 2025 development data.

Within narrow bins of predicted area, ask if larger predicted growth or
survival rates still identify the right echoes. This is a descriptive
diagnostic. None of its observed rates are forecast features.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from scripts.fart_lifetime import inventory, labels, long_fit, predict, response, train
from scripts.fart_moisture import sequence_run, storm_fit, surface_scores
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
N_BINS = 100
DRAWS = 3000


def components(
    area: np.ndarray, week: np.ndarray, y: np.ndarray, p: np.ndarray, nweek: int
) -> np.ndarray:
    """Sufficient statistics for a within-area regression by weather week."""
    if (
        area.shape != week.shape
        or area.shape != p.shape
        or y.shape != (*area.shape, 2)
        or not np.isfinite(p).all()
        or not np.isfinite(area).all()
        or not np.isfinite(y).all()
        or np.any(y[:, 0] > y[:, 1])
        or np.any(y < 0)
        or np.any((p < 0) | (p > 1) | (area < 0) | (area > 1))
        or np.any((week < 0) | (week >= nweek))
    ):
        raise ValueError("Invalid observations or predictions")
    bucket = np.minimum(N_BINS - 1, (N_BINS * area).astype(int))
    index = week * N_BINS + bucket
    hits, n = y.astype("d").T
    q = p.astype("d")
    return np.stack(
        [
            np.bincount(index, weights=t, minlength=nweek * N_BINS).reshape(
                nweek, N_BINS
            )
            for t in (n, hits, n * q, hits * q, n * q * q)
        ],
        axis=2,
    )


def discrimination(stats: np.ndarray, draws: np.ndarray) -> dict:
    """Pool cells with the same coverage bin, then center forecasts and labels."""
    if (
        stats.ndim != 3
        or stats.shape[1:] != (N_BINS, 5)
        or draws.shape[1] != len(stats)
        or np.min(stats) < 0
        or np.any(stats[..., 0] < stats[..., 1])
    ):
        raise ValueError("Unknown timing moments")
    pool = np.concatenate(
        (
            stats.sum(0, keepdims=True),
            (draws @ stats.reshape(len(stats), -1)).reshape(-1, N_BINS, 5),
        )
    )
    n, yes, p, yp, pp = np.moveaxis(pool, -1, 0)
    total = n.sum(1)
    # Counts can be less than one at fractional boundaries.
    den = np.where(n > 0, n, 1)
    var = np.maximum(0, (pp - p * p / den).sum(1))
    cov = (yp - p * yes / den).sum(1)
    slope = np.divide(cov, var, out=np.full_like(cov, np.nan), where=var > 1e-8)
    if total[0] <= 0 or not np.isfinite(slope[0]) or not np.isfinite(slope[1:]).any():
        raise ValueError("No variation within equal-coverage bins")
    return {
        "trials": float(total[0]),
        "measured": float(yes[0].sum() / total[0]),
        "predicted": float(p[0].sum() / total[0]),
        "spread": float(np.sqrt(var[0] / total[0])),
        "slope": float(slope[0]),
        "interval": np.nanquantile(slope[1:], [0.025, 0.975]).tolist(),
        "centered_mse_gain": float((2 * cov[0] - var[0]) / total[0]),
    }


def compare(
    area: np.ndarray, valid: np.ndarray, y: np.ndarray, output: np.ndarray
) -> dict:
    group, rep = surface_scores.records(valid, draws=DRAWS)
    result = {}
    for j, key in enumerate(response.HEADS):
        vals = components(area, group, y[:, j], output[:, j], rep.shape[1])
        result[key] = discrimination(vals, rep)
    return result


@torch.inference_mode()
def run(root: Path, dest: Path, seal: str = "") -> None:
    if dest.exists():
        raise FileExistsError(dest)
    table = labels.read(root / "fit/data", train.SEAL)
    _, y, idx = train.dataset(table, "field")
    t = table["valid"][idx]
    rows = (table["counts"][..., 0, :, :].sum(axis=(-2, -1)) >= 20) & table["support"]
    x = table["raw"][rows]
    if not np.array_equal(np.nonzero(rows)[0], idx):
        raise ValueError("Inconsistent examples")
    fields = {}
    for name, receipt in (("field", inventory.FIELD), ("supply", inventory.SUPPLY)):
        net = predict.Model.open(root / f"fit/{name}.npz", receipt, True)
        output = np.full((len(t), len(response.HEADS)), np.nan, "f")
        for k in range(storm_fit.K):
            selected = np.flatnonzero(storm_fit.group(t) == k)
            for start in range(0, len(selected), 65536):
                take = selected[start : start + 65536]
                output[take] = net.points(x[take], t[take], k)
        if not np.isfinite(output).all():
            raise ValueError("Unscored block")
        fields[name] = output
    if seal:
        features, prior, which, dates, hours = long_fit.read(
            root / "physical", "dev", long_fit.DEV
        )
        if (
            not np.array_equal(which, idx)
            or not np.array_equal(dates, table["valid"])
            or not np.array_equal(hours, table["lead"])
            or not np.array_equal(prior[:, :5], y[:, :5])
        ):
            raise ValueError("Different 2025 scans")
        for mode in long_fit.MODES:
            model = long_fit.load(root / "physical/models.npz", seal, mode)
            outputs = []
            for start in range(0, len(idx), 65536):
                z, _ = model(torch.from_numpy(features[start : start + 65536]))
                outputs.append(z.sigmoid().numpy())
            fields[mode] = np.concatenate(outputs)
    area = 0.75 * x[:, 0].astype("f") + 0.25 * fields["field"][:, 1]
    late = table["lead"][idx] >= 36
    blocks = {}
    for key, subset in (
        ("late", late),
        ("active", late & (area >= 0.12)),
        ("early", ~late),
    ):
        blocks[key] = {}
        for method, value in fields.items():
            result = compare(area[subset], t[subset], y[subset], value[subset])
            blocks[key][method] = result
            LOG.info(
                "%s %s slope %s",
                key,
                method,
                [round(result[h]["slope"], 3) for h in response.HEADS[2:]],
            )
    sequence_run.write(
        dest,
        {
            "year": 2025,
            "source": train.SEAL,
            "long": seal,
            "field": inventory.FIELD,
            "supply": inventory.SUPPLY,
            "code": sha(Path(__file__)),
            "bins": N_BINS,
            "groups": blocks,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seal", default="")
    a = cli.parse_args()
    run(a.root, a.out, a.seal)
