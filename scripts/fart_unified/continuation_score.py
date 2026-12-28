"""Check conditional rankings on common hits at fixed counts, independently of map issuance."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import cases
from scripts.fart_unified import continuation as net
from scripts.fart_unified import continuation_fit as fit
from scripts.fart_unified import (
    daily,
    formation_fit,
    satellite,
    timing_paths,
    timing_skill,
    timing_stability,
)

LOG = logging.getLogger(__name__)
COUNTS = {"extra": 1344, "fit": 2688, "triplets": 2835}


def measure(a: fit.Example, models: dict, arms: tuple) -> np.ndarray:
    """Each informative scene gets one AUC vote. Ties split the available sites."""
    result = np.zeros((3, len(arms) + 2, len(timing_skill.COLUMNS)), "d")
    if not a.common.any():
        return result
    if a.issue in models["issues"]:
        raise ValueError("Self prediction")
    estimates = [a.base, a.gentle, *(net.probability(a.point, models, k) for k in arms)]
    for i, ok in enumerate((a.common, a.common & a.gap, a.common & ~a.gap)):
        if not ok.any() or (i > 0 and a.point.lag == 1):
            continue
        wet = a.target[ok]
        count = int((a.base[ok] >= 20).sum())
        for j, p in enumerate(estimates):
            z = p[ok]
            hits, auc = timing_skill.rank(z, wet, count)
            bs = float(np.sum((z - wet) ** 2)) if j >= 2 else 0
            total = float(z.sum()) if j >= 2 else 0
            result[i, j] = [
                len(z),
                wet.sum(),
                count,
                hits,
                float(wet.any() and not wet.all()),
                auc,
                bs,
                total,
            ]
        if abs(result[i, 0, 3] - int((wet & (a.base[ok] >= 20)).sum())) > 1e-7:
            raise ValueError("Invalid r29a budget")
    if a.point.lag == 2 and not np.array_equal(
        result[0, 0, :4], result[1, 0, :4] + result[2, 0, :4]
    ):
        raise ValueError("Forecast histories do not partition hits")
    return result


def run(root: Path, group: str, pin: str, pool: str | None) -> None:
    cv2.setNumThreads(1)
    models = fit.read(root, bool(pool), pin)
    arms = net.LEVELS + (net.EXTENDED if pool else ())
    _, card = timing_skill.read(root, group)
    calendar, scores = [], []
    for a in fit.examples(root, group, pool):
        key = str(formation_fit.split(a.issue)) if group == "extra" else "-1"
        calendar.append((a.issue, a.end, a.point.lead, a.point.lag))
        scores.append(measure(a, models[key], arms))
    if len(scores) != 3 * COUNTS[group]:
        raise ValueError("Incomplete transition sample")
    issue, end, h, lag = np.asarray(calendar).T
    table = np.stack(scores)
    ticks = end if group == "triplets" else issue
    reference = np.array(
        cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
    )
    far = (
        daily.distant(end, reference)
        & daily.distant(end - 1, reference)
        & daily.distant(end - 2, reference)
    )
    result = {
        "group": group,
        "training": pin,
        "pool": pool,
        "method": digest(Path(__file__)),
        "maps": timing_paths.CENTER[group],
        "reference": timing_stability.BASELINE[group],
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (fit, net, timing_skill, daily)
        },
    }
    for sample in ("all", "separate") if group == "triplets" else ("all",):
        forecast = card["separate"] if sample == "separate" else card
        report = result[sample] = {}
        use = far if sample == "separate" else np.ones(len(h), bool)
        for band, mask in (("late", h >= 36), ("earlier", h < 36)):
            row = report[band] = {}
            for step, kind in ((1, "movement20"), (2, "two_hour20")):
                selected = use & mask & (lag == step)
                strata = ("common", "gap", "unbroken") if step == 2 else ("common",)
                study = row[str(step)] = {
                    key: timing_skill.describe(
                        table[selected, i], ticks[selected], timing_skill.BASE + arms
                    )
                    for i, key in enumerate(strata)
                }
                for n, m in (("wet", "retained"), ("clear", "stale")):
                    if study["common"][n] != forecast[band][kind][m]["eligible"]:
                        raise ValueError(
                            "Conditional population differs from official score"
                        )
                r = study["common"]
                LOG.info(
                    "%s %s lag %d, %d scenes, %d hits, area delta %.4f",
                    sample,
                    band,
                    step,
                    r["informative"],
                    r["cells"],
                    r["methods"]["area"]["delta_auc"],
                )
    output = fit.folder(root, bool(pool)) / f"comparison-{group}.json"
    LOG.info("Conditional ranking %s", freeze(output, result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=COUNTS)
    ap.add_argument("fit")
    ap.add_argument("--pool")
    args = ap.parse_args()
    run(args.root, args.group, args.fit, args.pool)
