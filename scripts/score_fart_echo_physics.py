"""Score private matched FART replays with nested probabilistic and dBZ tests.

Only 2025 is used to estimate parameters. Never persist these research fits in
a forecast directory. The saved JSON includes the standardization and fits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

LEADS = (13, 24, 36, 48, 60)
THRESHOLDS = (20, 35)
GROUPS = {
    "control": (),
    "moisture": ("depth_rh", "mid_rh", "dry_depth"),
    "dynamics": ("lift", "flux", "lapse", "humid_lift", "humid_flux"),
}
GROUPS["combined"] = GROUPS["moisture"] + GROUPS["dynamics"]
RIDGE = 20.0


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Ridge binomial regression on equal-area fractions, intercept unpenalized."""
    mean = x.mean(0)
    scale = x.std(0).clip(1e-6)
    design = np.column_stack((np.ones(len(x)), ((x - mean) / scale).clip(-5, 5)))
    penalty = np.diag(np.r_[0, np.full(x.shape[1], RIDGE)])
    beta = np.zeros(design.shape[1])
    if not 0 < y.mean() < 1:
        raise ValueError("Insufficient events")
    beta[0] = logit(y.mean())
    for _ in range(60):
        p = expit(design @ beta)
        gradient = design.T @ (p - y) + penalty @ beta
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + penalty
        step = np.linalg.solve(hessian, gradient)
        if np.abs(step).max() < 1e-7:
            return {
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "beta": beta.tolist(),
            }
        beta -= step / max(1.0, np.max(np.abs(design @ step)) / 3.0)
    raise RuntimeError("Binomial model did not converge")


def logits(model: dict, x: np.ndarray) -> np.ndarray:
    z = ((x - model["mean"]) / model["scale"]).clip(-5, 5)
    return model["beta"][0] + z @ model["beta"][1:]


def features(z: dict, hour: int) -> tuple[dict, np.ndarray]:
    raw = dict(zip(z["names"].tolist(), z["x"].astype(float).transpose(2, 0, 1)))
    day = z["valid"][:, None] / 24
    phase = 2 * np.pi * day
    pred = z["pred"]
    raw.update(
        lead=np.full(pred.shape[:2], hour),
        season_cos=np.cos(phase / 365.25),
        season_sin=np.sin(phase / 365.25),
        time_cos=np.cos(phase),
        time_sin=np.sin(phase),
        rain_sq=raw["log_rain"] ** 2,
        pop_sq=raw["pop"] ** 2,
        mean_dbz=np.maximum(0, pred.astype(float)).mean(2),
        coverage20=(pred >= 20).mean(2),
        coverage35=(pred >= 35).mean(2),
    )
    names = [key for key in raw if key not in GROUPS["combined"]] + list(
        GROUPS["combined"]
    )
    x = np.stack(np.broadcast_arrays(*(raw[key] for key in names)), axis=-1)
    return {name: i for i, name in enumerate(names)}, x.reshape(-1, len(names))


def load(root: Path, year: int) -> list:
    result = []
    for h in LEADS:
        with np.load(root / f"{year}-{h}.npz", allow_pickle=False) as data:
            z = dict(data)
        if not (z["day"] // 10000 == year).all() or len(np.unique(z["valid"])) != len(
            z["valid"]
        ):
            raise ValueError("Unexpected target date or duplicate scan")
        if result:
            for name in ("day", "valid", "site", "obs", "names"):
                if not np.array_equal(z[name], result[0][name]):
                    raise ValueError(f"Unmatched {name} at F{h}")
        if not np.isfinite(z["x"]).all() or not np.isfinite(z["pred"]).all():
            raise ValueError("Invalid predictors")
        z["keys"], z["design"] = features(z, h)
        result.append(z)
    return result


def train(development: list) -> dict:
    keys = development[0]["keys"]
    x = np.vstack([z["design"] for z in development])
    models = {}
    for threshold in THRESHOLDS:
        y = np.concatenate(
            [(z["obs"] >= threshold).mean(2).ravel() for z in development]
        )
        models[threshold] = {}
        for name, extra in GROUPS.items():
            fields = [
                key for key in keys if key not in GROUPS["combined"] or key in extra
            ]
            params = fit(x[:, [keys[k] for k in fields]], y)
            models[threshold][name] = dict(params, fields=fields)
    return models


def predict(z: dict, models: dict) -> dict:
    return {
        t: {
            key: logits(
                model, z["design"][:, [z["keys"][k] for k in model["fields"]]]
            ).reshape(z["obs"].shape[:2])
            for key, model in fits.items()
        }
        for t, fits in models.items()
    }


def adjust(dbz: np.ndarray, odds: dict) -> np.ndarray:
    """Probe a bounded intensity change within extant echoes. No new cells."""
    raw = dbz.astype(np.float32)
    low, high = [
        (odds[t]["combined"] - odds[t]["control"])[..., None] for t in THRESHOLDS
    ]
    fraction = ((raw - 20) / 15).clip(0, 1)
    delta = (2 * ((1 - fraction) * low + fraction * high)).clip(-3, 3)
    return np.where(raw >= 5, (raw + delta).clip(5, 75), raw)


def aggregate(z: dict, models: dict) -> dict:
    """Sufficient statistics per matched scan for paired block resampling."""
    odds = predict(z, models)
    baseline = z["pred"].astype(float)
    candidate = adjust(baseline, odds)
    stats = {}
    for t, fits in odds.items():
        truth = z["obs"] >= t
        y = truth.mean(2)
        row = {
            "obs": y.sum(1),
            "squares": (y**2).sum(1),
            "n": np.full(len(y), y.shape[1]),
        }
        # Where are the missed cells? These nested counts are only diagnostics.
        # No targets determine a predictor or a feature transformation.
        maximum = baseline.max(2)
        row["empty"] = (y * (maximum < 5)).sum(1)
        row["too_weak"] = (y * (maximum < t - 3)).sum(1)
        row["patch_miss"] = (y * (maximum < t)).sum(1)
        row["cell_weak"] = (truth & (baseline < t - 3)).mean(2).sum(1)
        if "pop" in z["keys"]:
            pop = z["design"][:, z["keys"]["pop"]].reshape(y.shape)
            row["dry"] = (y * (pop < 0.09)).sum(1)
        for name, value in fits.items():
            p = expit(value)
            # Per-cell Brier score when all cells in a patch have the same probability.
            row[name] = (p * p - 2 * p * y + y).sum(1)
            row[name + "_mse"] = ((p - y) ** 2).sum(1)
            row[name + "_empty_mse"] = (((p - y) ** 2) * (maximum < 5)).sum(1)
        for name, dbz in (("sharp", baseline), ("adjusted", candidate)):
            yes = dbz >= t
            f = yes.mean(2)
            row[name + "_events"] = f.sum(1)
            row[name + "_hit"] = (yes & truth).mean(2).sum(1)
            row[name + "_f2"] = (f**2).sum(1)
            row[name + "_fy"] = (f * y).sum(1)
        stats[t] = row
    return stats


def report(rows: list[dict], hours: np.ndarray) -> dict:
    """Resample contiguous seven-day blocks, keeping all leads, cells and scans together."""
    weeks = (hours - hours.min()) // (24 * 7)
    block = np.unique(weeks, return_inverse=True)[1]
    count = int(block.max()) + 1
    weights = np.random.default_rng(62026).multinomial(
        count, np.full(count, 1 / count), 2000
    )
    sums = {}
    for key in rows[0]:
        values = np.sum([r[key] for r in rows], axis=0)
        sums[key] = np.r_[values.sum(), weights @ np.bincount(block, weights=values)]

    def interval(x: np.ndarray) -> list:
        return [float(x[0]), *np.nanpercentile(x[1:], (2.5, 97.5)).tolist()]

    def divide(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)

    n, obs = sums["n"], sums["obs"]
    out = {"observed_fraction": float(obs[0] / n[0]), "blocks": count}
    out["share_of_observed"] = {
        key: float(divide(sums[key], obs)[0])
        for key in ("empty", "too_weak", "patch_miss", "cell_weak", "dry")
        if key in sums
    }
    for model in GROUPS:
        out[model] = {
            "brier": float(sums[model][0] / n[0]),
            "brier_gain_pct": interval(
                100 * (1 - divide(sums[model], sums["control"]))
            ),
            "fraction_mse": float(sums[model + "_mse"][0] / n[0]),
            "fraction_gain_pct": interval(
                100 * (1 - divide(sums[model + "_mse"], sums["control_mse"]))
            ),
            "empty_gain_pct": interval(
                100
                * (1 - divide(sums[model + "_empty_mse"], sums["control_empty_mse"]))
            ),
        }
    for name in ("sharp", "adjusted"):
        events, hits = sums[name + "_events"], sums[name + "_hit"]
        fss = divide(2 * sums[name + "_fy"], sums[name + "_f2"] + sums["squares"])
        csi = divide(hits, events + obs - hits)
        out[name] = {
            "bias": float(divide(events, obs)[0]),
            "fss33": float(fss[0]),
            "csi": float(csi[0]),
            "detection": float(divide(hits, obs)[0]),
            "false_alarm_ratio": float(divide(events - hits, events)[0]),
        }
        if name == "sharp":
            f0, c0 = fss, csi
        else:
            out["delta_fss33"] = interval(fss - f0)
            out["delta_csi"] = interval(csi - c0)
    return out


def metadata(z: dict) -> dict:
    return {
        "scans": len(z["day"]),
        "days": len(np.unique(z["day"])),
        "sites": len(np.unique(z["site"])),
        "patches_per_scan": z["obs"].shape[1],
        "first": int(z["day"].min()),
        "last": int(z["day"].max()),
        "cells_per_lead": int(z["obs"].size),
        "wet_scans": {t: int((z["obs"] >= t).any((1, 2)).sum()) for t in THRESHOLDS},
    }


def evaluate(root: Path, dest: Path) -> None:
    development = load(root, 2025)
    info = metadata(development[0])
    models = train(development)
    del development
    test = load(root, 2026)
    if info["last"] >= test[0]["day"].min():
        raise ValueError("Training/evaluation overlap")
    results = {h: aggregate(z, models) for h, z in zip(LEADS, test)}
    scores = {}
    for name, leads in [(str(h), [h]) for h in LEADS] + [
        ("late", [36, 48, 60]),
        ("all", LEADS),
    ]:
        scores[name] = {
            t: report([results[h][t] for h in leads], test[0]["valid"])
            for t in THRESHOLDS
        }
    output = {
        "development": info,
        "evaluation": metadata(test[0]),
        "scores": scores,
        "models": models,
    }
    dest.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    evaluate(args.directory, args.dest)
