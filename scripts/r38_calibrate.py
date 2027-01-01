"""Estimate Pacific intensity thresholds on the development year alone.

Fit the cutoffs for each lead group on all 2025 cases together. They are
fixed across space, storms and dry days. No quota is imposed on a forecast.
Only observed radar and the candidate's event probabilities are used.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_structure as spatial
from pipeline.plains.pacific_decoder import EVENTS
from scripts.r38_verify import BANDS
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
NBINS = 8192
KNOTS = (2, 8, 15.5)


def histograms(root: Path, run: str, structure: float, *, year: int = 2025) -> tuple:
    if year != 2025:
        raise ValueError("Only 2025 may inform calibration")
    bins = np.zeros((3, 3, NBINS), np.int64)
    positive = np.zeros((3, 3), np.int64)
    names = []
    for path in sorted((root / "probability" / run).glob("2025??????.npz")):
        with np.load(path) as candidate, np.load(root / "truth" / path.name) as radar:
            if int(radar["issue"]) != issue_hour(path.stem) or int(
                candidate["issue"]
            ) != int(radar["issue"]):
                raise ValueError("Wrong launch")
            if not np.array_equal(radar["times"][0], candidate["start"][1]):
                raise ValueError("Different launch radar")
            p = candidate["prob"].astype("f")
            if structure:
                p = spatial.localize(p, candidate["evidence"], structure)
            y = radar["dbz"][1:]
            top = radar["ceiling"][1:, :, None, None]
        if not np.isfinite(p).all():
            raise ValueError("Invalid scores")
        names.append(path.stem)
        for i, tag in enumerate(["early", "middle", "late"]):
            lo, hi = BANDS[tag]
            st = slice(lo - 1, hi)
            for j, k in enumerate(EVENTS):
                ok = y[st] > -100
                if k == 35:
                    ok &= ~((top[st] < 35) & (y[st] >= top[st]))
                ix = (p[st, :, j][ok] * NBINS).astype(int).clip(0, NBINS - 1)
                bins[i, j] += np.bincount(ix, minlength=NBINS)
                positive[i, j] += np.count_nonzero(ok & (y[st] >= k))
    if not names or (positive == 0).any():
        raise ValueError("Insufficient events")
    return bins, positive, names


def threshold(hist: np.ndarray, n: float) -> float:
    cdf = np.cumsum(hist[::-1])
    i = np.searchsorted(cdf, n)
    return float(np.clip((NBINS - i - 0.5) / NBINS, 0.001, 0.999))


def fit(
    bins: np.ndarray,
    obs: np.ndarray,
    names: list[str],
    bias: tuple[float, ...],
    strength: float,
    regularize: float = 0.27,
    *,
    phased: bool = False,
) -> dict:
    """Shrink lead-specific log odds slightly toward the pooled annual sample."""
    if (
        len(bias) not in (3, 9)
        or not np.isfinite(bias).all()
        or min(bias) <= 0
        or max(bias) > 6
        or not 0 <= regularize <= 1
    ):
        raise ValueError("Invalid calibration parameters")
    ratios = np.asarray(bias, float).reshape(-1, 3)
    ratios = np.broadcast_to(ratios, (3, 3))

    def logit(p: float) -> float:
        return float(np.log(p / (1 - p)))

    table = []
    for i in range(len(bins)):
        levels = []
        for j, b in enumerate(ratios[i]):
            pooled = threshold(bins[:, j].sum(0), obs[:, j].sum() * b)
            local = threshold(bins[i, j], obs[i, j] * b)
            z = logit(local) * (1 - regularize) + logit(pooled) * regularize
            levels.append(round(float(1 / (1 + np.exp(-z))), 6))
        table.append(levels)
    # A wide middle interval must not force early echo probabilities to
    # satisfy the same thresholds. Retain smooth changes across the joins.
    if phased:
        table = [table[i] for i in (0, 1, 1, 2)]
    return {
        "hours": (2, 6, 10, 15.5) if phased else KNOTS,
        "levels": table,
        "response": "ordinal",
        "structure": strength,
        "bias": bias,
        "observed_counts": obs.tolist(),
        "regularize": regularize,
        "launches": names,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--bias", nargs="+", type=float, default=(1.20, 1.45, 1.20))
    p.add_argument("--phased", action="store_true")
    p.add_argument("--regularize", type=float, default=0.27)
    p.add_argument("--national-base", action="store_true")
    p.add_argument("--handover", action="store_true")
    p.add_argument("--structure", type=float, default=0.0)
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    data = histograms(opt.root, opt.run, opt.structure)
    config = fit(*data, opt.bias, opt.structure, opt.regularize, phased=opt.phased)
    config["background"] = "r36c" if opt.national_base else "r37"
    config["handover"] = opt.handover
    manifest = json.loads(
        (opt.root / "probability" / opt.run / "models.json").read_text()
    )
    config["moisture"] = manifest.get("moisture", 0.0)
    dest = opt.root / "settings"
    dest.mkdir(exist_ok=True)
    (dest / f"{opt.name}.json").write_text(json.dumps(config, indent=2))
    LOG.info("Fitted %s on %d launches %s", opt.name, len(data[-1]), config["levels"])


if __name__ == "__main__":
    main()
