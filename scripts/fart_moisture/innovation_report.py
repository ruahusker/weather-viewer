"""Assess FART error-correction candidates with entire weeks kept together.

All years in this module are development years. Candidate comparisons use
the exact same set of station reports. Group by valid date since different
lead times can share a measurement. Do not claim independent validation.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import innovation_fit as fit
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)


def weekly(
    valid: np.ndarray, values: np.ndarray, draws: int = 4000
) -> tuple[np.ndarray, int]:
    if valid.ndim != 1 or len(values) != len(valid) or not len(values) or draws < 1:
        raise ValueError("Missing matched forecast times")
    block = (valid.astype("i8") - timestamp(2025)) // 168
    _, which = np.unique(block, return_inverse=True)
    weeks = int(np.max(which)) + 1
    data = np.zeros((weeks, *values.shape[1:]), float)
    np.add.at(data, which, values)
    rng = np.random.default_rng(671527)
    w = rng.multinomial(weeks, np.full(weeks, 1 / weeks), size=draws)
    total = w @ data.reshape(weeks, -1)
    return np.concatenate(
        [data.sum(axis=0, keepdims=True), total.reshape(draws, *values.shape[1:])]
    ), weeks


def statistics(totals: np.ndarray) -> np.ndarray:
    n, bias, absolute, square = np.moveaxis(totals, -1, 0)
    if np.any(n <= 0) or np.any(n != n[..., :1]) or not np.isfinite(totals).all():
        raise ValueError("Mismatched observations")
    return np.stack(
        [bias / n, absolute / n, np.sqrt(np.maximum(0, square / n))], axis=-1
    )


def report(stats: np.ndarray, times: np.ndarray, names: list[str]) -> dict:
    total, weeks = weekly(times, stats)
    score = statistics(total)
    delta = score - score[:, :1]
    limits = np.quantile(delta[1:], [0.025, 0.975], axis=0)

    def values(k: int) -> dict:
        return {
            "errors": score[0, k].round(7).tolist(),
            "difference": delta[0, k].round(7).tolist(),
            "lower": limits[0, k].round(7).tolist(),
            "upper": limits[1, k].round(7).tolist(),
        }

    return {
        "n": int(total[0, 0, 0]),
        "weeks": weeks,
        "hours": len(np.unique(times)),
        "methods": {key: values(k) for k, key in enumerate(names)},
    }


def describe(file: Path) -> dict:
    with np.load(file, allow_pickle=False) as z:
        when, lead = z["valid"], z["lead"]
        data = z["stats"]
        names = z["names"].tolist()
        fitinfo = json.loads(str(z["fit"]))
        strength = z["change"]
        if (
            names[0] != "core"
            or sorted(names[1:]) != sorted(fitinfo["models"])
            or fitinfo["years"] != list(range(2020, 2025))
            or fitinfo["code"] != fit.identity()
            or str(z["observed"]) != fit.archive.TRAINING[2025]
            or not np.array_equal(when, z["issue"] + lead)
            or np.any((when < timestamp(2025)) | (when >= timestamp(2026)))
            or len(when) != 1695
            or len(np.unique(np.stack([when, lead], -1), axis=0)) != len(when)
            or data.shape != (len(when), len(names), 4)
            or not np.isfinite(strength).all()
        ):
            raise ValueError("Unrecognized forecast cohort")
    late = lead >= 36
    subsets = {
        "late": late,
        **{str(int(h)): lead == h for h in np.unique(lead)},
        "rising": late & (strength >= 1.0),
        "falling": late & (strength <= -1.0),
    }
    result = {k: report(data[v], when[v], names) for k, v in subsets.items() if v.any()}
    return {
        "source": sha(file),
        "code": sha(Path(__file__)),
        "field": fitinfo["field"],
        "scope": "2025 development, F36+ main, 1 hPa or more in the previous six hours for trend subsets",
        "order": ["bias", "mae", "rmse"],
        "bounds": "Paired 95% from 4000 resampled valid weeks, unadjusted for selection",
        "groups": result,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output, describe(args.data))
    LOG.info("Saved %s %s", args.output, sha(args.output))
