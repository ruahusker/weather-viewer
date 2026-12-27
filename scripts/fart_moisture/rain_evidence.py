"""Compute paired valid-week uncertainty without counting dependent gauges twice."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import rain_confirm as confirmed
from scripts.fart_moisture import rain_distribution as dist
from scripts.fart_moisture import rain_lock, rain_score
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)


def comparison(a: np.ndarray, b: np.ndarray, n: np.ndarray) -> dict:
    """Compare total losses and the same denominator for every resampled week."""
    if (
        a.shape != b.shape
        or n.shape != a.shape
        or n.shape != (53,)
        or (n < 0).any()
        or not np.isfinite(a + b + n).all()
    ):
        raise ValueError("Bad weekly scores")
    active = n > 0
    if active.sum() < 40 or np.any((a[~active] != 0) | (b[~active] != 0)):
        raise ValueError("Insufficient paired blocks")
    x, y, w = (v[active] for v in (a, b, n))
    cfg = json.loads(rain_lock.DECISION.read_bytes())["resampling"]
    if cfg["block_hours"] != 168:
        raise ValueError("Unknown sampling interval")
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.integers(0, len(x), (cfg["draws"], len(x)))
    res = (y - x)[idx].sum(1) / w[idx].sum(1)
    ci = cfg["two_sided_alpha"] * 0.5
    return {
        "blocks": len(x),
        "n": int(w.sum()),
        "reference": float(x.sum() / w.sum()),
        "selected": float(y.sum() / w.sum()),
        "change": float((y - x).sum() / w.sum()),
        "relative_percent": float(100 * (y.sum() / x.sum() - 1))
        if x.sum() > 0
        else None,
        "paired_interval": np.quantile(res, [ci, 1.0 - ci]).tolist(),
        "fewer": int((y < x).sum()),
    }


def amount(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if (
            meta["lock"] != confirmed.PIN
            or meta["code"] != sha(Path(confirmed.__file__))
            or int(z["year"]) != 2026
            or tuple(z["methods"]) != rain_lock.TRIALS
            or z["quality"][1:, 1:].any()
        ):
            raise ValueError("Wrong comparison or incoherent amount")
        names = [k for k in z if "/" in k]
        groups = {k: z[k] for k in names}
        if "water/F24" in groups:
            for label in ("water", "snow10", "kuchera"):
                groups[label + "/pooled"] = sum(
                    groups[label + "/F" + str(h)] for h in (24, 42, 60)
                )
        evidence = {}
        for name, v in groups.items():
            fields = (
                rain_score.STATS
                if v.shape[2] == len(rain_score.STATS)
                else rain_score.PROB_STATS
            )
            pairs = {}
            for j, field in enumerate(fields):
                left = v[:, 0, j]
                right = v[:, -1, j]
                np.testing.assert_array_equal(left[:, 1], right[:, 1])
                if (left[:, 1] > 0).sum() < 40:
                    continue
                pairs[field] = comparison(left[:, 0], right[:, 0], left[:, 1])
            evidence[name] = pairs
        return {
            "sha256": sha(path),
            "weekly": evidence,
            "checks": z["quality"].tolist(),
        }


def wet(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["lock"]) != confirmed.PIN
            or tuple(z["labels"]) != (*dist.STATS, "n")
            or str(z["receipt"]) != sha(path.parent / "predictions.npz")
        ):
            raise ValueError("Different distribution test")
        evidence = {}
        names = z["methods"].tolist()
        for name, g in zip(
            ["F24", "F42", "F60", "pooled"], [*z["sums"], z["sums"].sum(0)], strict=True
        ):
            pairs = {}
            for field, ref in [
                ("mae", "r28a"),
                ("brier", "fixed"),
                ("brier", "independent"),
                ("mse", "r28a"),
            ]:
                left = g[:, names.index(ref)]
                right = g[:, names.index(rain_lock.METHOD)]
                np.testing.assert_array_equal(left[:, -1], right[:, -1])
                k = dist.STATS.index(field)
                pairs[field + "-" + ref] = comparison(
                    left[:, k], right[:, k], right[:, -1]
                )
            ratios = {}
            for method, v in zip(names, g.sum(0), strict=True):
                hit, obs, pred, fd, dry, brier, mae, mse, y, x, heavy, hn, n = v
                ratios[method] = {
                    "csi": hit / (obs + pred - hit),
                    "pod": hit / obs,
                    "far": 1.0 - hit / pred,
                    "on_dry": fd / dry,
                    "brier": brier / n,
                    "mae": mae / n,
                    "rmse": np.sqrt(mse / n),
                    "observed": y / n,
                    "mean": x / n,
                    "heavy_mae": heavy / hn,
                }
            evidence[name] = {"totals": ratios, "weekly": pairs}
        return {"sha256": sha(path), "evidence": evidence}


def run(root: Path, source: str) -> dict:
    rain_lock.check(root, confirmed.PIN)
    if source == "hourly":
        data = amount(root / "hourly-result.npz")
        main = data["weekly"]["hour/all"]["mse"]
    else:
        folder = root / f"{source}-2026"
        water = amount(folder / "amount.npz")
        risk = wet(folder / "wet.npz")
        pairs = risk["evidence"]["pooled"]["weekly"]
        main = {
            "mean": water["weekly"]["water/pooled"]["mse"],
            "median": pairs["mae-r28a"],
            "probability": pairs["brier-fixed"],
        }
        data = {"water": water, "risk": risk}
    return {
        "source": source,
        "decision": confirmed.PIN,
        "primary": main,
        "results": data,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", choices=("hourly", *rain_lock.SOURCES))
    args = p.parse_args()
    result = run(args.root, args.source)
    write(args.root / ("weekly-" + args.source + ".json"), result)
    LOG.info("%s %s", args.source, result["primary"])
