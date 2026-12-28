"""Short-range calibration and fixed-area placement diagnostics on 2025 launch scans.

These are probability comparisons. The operational tracked F04–12 blend
is unchanged. Save predictions before any call that reads the endpoint.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, lagged, train
from scripts.fart_unified import transition_data as data
from scripts.fart_unified import transition_fit as fit
from scripts.fart_unified import transition_forecast as pred
from scripts.fart_unified import transition_inputs as src

LOG = logging.getLogger(__name__)
TRIALS = tuple(fit.GROUPS)
DRAWS = 8000


def policy(trial: str, model: str) -> dict:
    return {
        "code": digest(Path(__file__)),
        "inputs": src.SHORT["development"],
        "trial": trial,
        "model": model,
        "arms": ["raw", "initial", *fit.GROUPS[trial]],
        "inference": digest(Path(pred.__file__)),
        "marginal": "excluded-year ensemble",
        "unknown": lagged.UNKNOWN,
    }


def issue(root: Path, trial: str, model: str) -> None:
    lagged.setup()
    d = src.Daily(root, "development")
    nets = pred.Ensemble(
        root, model, list(fit.GROUPS[trial]), trial == "transition-observed"
    )
    dest = train.folder(root, trial) / "short"
    dest.mkdir(exist_ok=True)
    method = freeze(dest / "method.json", policy(trial, model))
    files = {}
    for i, t in enumerate(d.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research reserve")
        a = d.get(t)
        p = nets.issue(a)
        stack = np.stack(
            [p["initial"][0], *(p[k][2] for k in ("initial", *fit.GROUPS[trial]))], 1
        ).astype("f2")
        file = dest / f"{t}.npz"
        if not file.exists():
            with file.with_suffix(".part").open("wb") as out:
                np.savez_compressed(
                    out, issue=t, site=a.s, lead=a.h, p=stack, method=method
                )
            file.with_suffix(".part").replace(file)
        with np.load(file, allow_pickle=False) as z:
            if (
                str(z["method"]) != method
                or int(z["issue"]) != t
                or any(
                    not np.array_equal(z[key], v)
                    for key, v in (("site", a.s), ("lead", a.h), ("p", stack))
                )
            ):
                raise ValueError("Changing short forecast")
        files[str(t)] = digest(file)
        if i == 1 or i % 100 == 0:
            LOG.info("Issued %d/%d", i, len(d.issues))
    LOG.info(
        "Short forecasts %s",
        freeze(dest / "receipt.json", {"method": method, "files": files}),
    )


def ranked(p: np.ndarray, area: np.ndarray, n: int) -> np.ndarray:
    """Top n probabilities with a stable position tie break and no truth input."""
    if (
        area.dtype != bool
        or p.shape != area.shape
        or not np.all((p >= 0) & (p <= 1))
        or not 0 <= n <= int(area.sum())
    ):
        raise ValueError("Unexpected forecast budget")
    pos = np.flatnonzero(area)
    tie = (pos.astype("u8") * 2654435761) % 2**32
    order = np.lexsort((tie, -p.ravel()[pos]))
    out = np.zeros_like(area)
    out.flat[pos[order[:n]]] = True
    return out


def measure(y: np.ndarray, p: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Brier on all common targets, matched area within the projected footprint."""
    valid = np.isfinite(y)
    known = valid & (z != lagged.UNKNOWN)
    projected = known & (z >= 80)
    if y.shape != z.shape or p.shape[1:] != z.shape or not valid.any():
        raise ValueError("No common short comparison")
    if known.any():
        pair = metrics.Match(np.where(known, y, np.nan), p[0])
        k, div, target = pair.boxes[11]
        obs = target[:, 1]
    else:
        k = np.zeros_like(known)
        div = np.empty((0, 1), "f")
        obs = np.empty(0, "f")
    n = int(projected.sum())
    rows = []
    for a in p:
        b = ranked(a, known, n)
        frac = metrics.box(b, 11)[k] / div[:, 0]
        # Projection-free and projected errors use the respective common masks.
        actual = (y >= 20).astype("f")
        err = (a - actual) ** 2
        rows.append(
            [
                int(valid.sum()),
                actual[valid].sum(),
                float(a[valid].sum(dtype="d")),
                float(err[valid].sum(dtype="d")),
                int(known.sum()),
                n,
                int((b & (y >= 20)).sum()),
                2 * (frac * obs).sum(dtype="d"),
                (frac**2 + obs**2).sum(dtype="d"),
                float(err[known].sum(dtype="d")),
            ]
        )
    return np.asarray(rows, "d")


def evaluate(values: np.ndarray, valid: np.ndarray, names: list[str]) -> dict:
    blocks, draws = surface_scores.records(valid, draws=DRAWS)
    byweek = np.zeros((draws.shape[1], len(names), 10), "d")
    np.add.at(byweek, blocks, values)
    pooled = byweek.sum(0)
    sample = (draws @ byweek.reshape(len(byweek), -1)).reshape(
        len(draws), len(names), 10
    )

    def interval(a: int, b: int) -> dict:
        v = metrics.ratio(pooled[:, a], pooled[:, b])
        samples = metrics.ratio(sample[:, :, a], sample[:, :, b])
        if not np.isfinite(v).all():
            raise ValueError("No valid pairs")
        return {
            key: {
                "value": float(v[i]),
                "change_from_calibrated": float(v[i] - v[1]),
                "interval": surface_scores.bounds(samples[:, i] - samples[:, 1]),
            }
            for i, key in enumerate(names)
        }

    return {
        "cases": len(valid),
        "weeks": len(byweek),
        "measured": int(pooled[0, 0]),
        "observed": float(pooled[0, 1] / pooled[0, 0]),
        "supported": int(pooled[0, 4]),
        "projected_wet": int(pooled[0, 5]),
        "brier": interval(3, 0),
        "brier_supported": interval(9, 4),
        "forecast_fraction": interval(2, 0),
        "hits_at_equal_count": pooled[:, 6].astype(int).tolist(),
        "placement": interval(7, 8),
    }


def verify(root: Path, trial: str, model: str, pin: str) -> None:
    lagged.setup()
    d = src.Daily(root, "development")
    folder = train.folder(root, trial) / "short"
    meta = archive.read(folder / "receipt.json", pin)
    cfg = archive.read(folder / "method.json", meta["method"])
    if cfg != policy(trial, model) or set(map(int, meta["files"])) != set(d.issues):
        raise ValueError("Wrong short experiment")
    labels = arrays.receipt(
        root, "development", "outcomes", arrays.OUTCOMES["development"]
    )
    names = cfg["arms"]
    terms, leads, stamps = [], [], []
    for t in d.issues:
        a = d.get(t)
        path = folder / f"{t}.npz"
        if digest(path) != meta["files"][str(t)]:
            raise ValueError("Wrong archive")
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["method"]) != meta["method"]
                or int(z["issue"]) != t
                or not np.array_equal(a.s, z["site"])
                or not np.array_equal(a.h, z["lead"])
            ):
                raise ValueError("Unpaired forecasts")
            p = z["p"].astype("f")
        y = data.outcomes(d.source.home / "outcomes", labels, a, True)
        for h, current, probs, proj in zip(a.h, y, p, a.projection, strict=True):
            leads.append(int(h))
            stamps.append(t + int(h))
            terms.append(measure(current, probs, proj))
    h, valid, values = np.array(leads), np.array(stamps), np.array(terms)
    if len(h) != 1371 or values.shape != (1371, len(names), 10):
        raise ValueError("Incomplete development scan set")
    result = {
        "forecast": pin,
        "measurements": arrays.OUTCOMES["development"],
        "order": names,
    }
    for k, ok in (("early", h <= 9), ("later", h >= 10)):
        result[k] = evaluate(values[ok], valid[ok], names)
        LOG.info(
            "%s Brier %s",
            k,
            {n: round(v["value"], 6) for n, v in result[k]["brier"].items()},
        )
    LOG.info("Short report %s", freeze(folder / "report.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial", choices=TRIALS)
    ap.add_argument("model")
    ap.add_argument("--verify")
    a = ap.parse_args()
    if a.verify:
        verify(a.root, a.trial, a.model, a.verify)
    else:
        issue(a.root, a.trial, a.model)
