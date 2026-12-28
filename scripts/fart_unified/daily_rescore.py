"""Compare registered and stricter 20 dBZ radar over complete daily windows.

All three endpoints use the same treatment, including earlier endpoints of
a transition that ends at F36. Pool every original exposure and also report
the exact previously separated calendar. No masks change forecast inputs.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as stats
from scripts.fart_moisture import metrics, placement, surface_scores
from scripts.fart_storm import archive, cases, evaluation, score
from scripts.fart_unified import (
    arrays,
    daily,
    daily_targets,
    dry_diagnosis,
    polar_daily,
    polar_fields,
    polar_rescore,
    region_preds,
    satellite,
    trio,
    trio_driver,
    trio_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
TESTS = ("original", "rho90", "rho95", "two_levels")


def exposure(site: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Give each antenna and valid hour total weight one across launch leads."""
    if times.ndim != 1 or site.shape != times.shape or not len(times):
        raise ValueError("Expected paired verification times")
    keys = list(zip(site, times, strict=True))
    count = Counter(keys)
    return np.array([1.0 / count[k] for k in keys])


def balanced(data: dict, ok: np.ndarray) -> dict:
    times = data["valid"][ok]
    w = exposure(data["site"][ok], times)
    blocks = surface_scores.records(times, draws=8000)
    counts = stats.combine(data["scores"][ok, :, 1] * w[:, None, None], *blocks)
    same = stats.combine(data["placed"][ok] * w[:, None], *blocks)
    if not np.allclose(counts[:, 0, :2], counts[:, 1, :2]):
        raise ValueError("Unpaired radar data")
    n, y, p, h = np.moveaxis(counts[..., :4], -1, 0)
    values = metrics.scores(counts)
    return {
        "frames": len(times),
        "site_hours": round(float(w.sum())),
        "weeks": blocks[1].shape[1],
        "equal_area20": stats.paired(placement.compute(same)),
        "false_per_1000": stats.paired(metrics.ratio(1000 * (p - h), n - y)),
        **{
            k: stats.paired(values[..., metrics.SCORES.index(k)])
            for k in ("fss33", "fss99", "far", "csi", "detection")
        },
    }


class Measurements:
    def __init__(self, root: Path, inputs: str, fields: str) -> None:
        src = daily_targets.source(root)
        inventory = archive.read(src / "receipt.json", inputs)
        self.path = daily_targets.dest(root)
        self.rec = archive.read(self.path / "receipt.json", fields)
        expected = {
            "source": inputs,
            "settings": inventory["method"],
            "masks": digest(Path(polar_fields.__file__)),
        }
        if (
            archive.read(src / "method.json", inventory["method"])
            != daily_targets.design()
            or archive.read(self.path / "method.json", self.rec["method"]) != expected
            or len(inventory["files"]) != daily_targets.SIZE
            or set(inventory["files"]) != set(self.rec["files"])
        ):
            raise ValueError("Incomplete native screens")
        self.used = set()
        self.seen = set()
        self.n = 0
        self.positive = 0

    def one(self, site: str, t: int, y: np.ndarray) -> np.ndarray:
        name = daily_targets.key(site, t)
        good = np.isfinite(y)
        if y.shape != (128, 128) or y.dtype != np.float32 or np.isinf(y).any():
            raise ValueError("Invalid measured support")
        if good.any():
            self.seen.add(name)
            self.n += 1
        if not (y >= 20).any():
            if name in self.rec["files"] and good.any():
                raise ValueError("Wet hour became clear")
            z = np.zeros((len(TESTS), 128, 128), bool)
        else:
            self.positive += 1
            f = self.path / (name + ".npz")
            if digest(f) != self.rec["files"][name]:
                raise ValueError("Changed daily masks")
            values = polar_fields.read(f, name, self.rec["method"], y)
            z = values[[polar_fields.hits.TESTS.index(k) for k in TESTS]]
            self.used.add(name)
        return np.where(good, 20 * z, np.nan).astype("f")

    def complete(self) -> None:
        if self.used != set(self.rec["files"]) or (
            len(self.seen),
            self.n,
            self.positive,
        ) != (4192, 5069, 4226):
            raise ValueError("Unmatched daily sample")


def evaluate(root: Path, inputs: str, fields: str, other: list | None = None) -> str:
    name = polar_daily.ARMS[0]
    maps = dry_diagnosis.PINS["triplets"]
    signed = polar_daily.ORIGINAL
    if other:
        name = polar_daily.ARMS[1]
        maps, signed = other
    work = window_maps.folder(root, "triplets", name)
    previous = np.asarray(
        cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
    )
    ctl = archive.read(work.parent / "receipt.json", region_preds.TRIPLETS)
    rec = archive.read(work / "receipt.json", maps)
    report = archive.read(work / "timing/report.json", signed)
    spec = archive.read(work / "timing/method.json", report["signature"])
    plan = trio.read(root, trio_driver.PLAN)
    expected = {
        "trial": "pairs-matched",
        "name": name,
        "controls": region_preds.TRIPLETS,
        "maps": maps,
        "plan": trio_driver.PLAN,
        "radar": polar_daily.RADAR,
        "known": arrays.OUTCOMES["development"],
        "gap": daily.GAP,
        "distant": satellite.PLANS["fit"],
        "code": digest(Path(trio_score.__file__)),
    }
    if any(spec[k] != v for k, v in expected.items()) or any(
        set(map(int, r["files"])) != set(plan) for r in (report, rec, ctl)
    ):
        raise ValueError("Different original comparison")
    radar = archive.read(root / "unified/triplets/radar/receipt.json", spec["radar"])
    prior = arrays.receipt(root, "development", "outcomes", spec["known"])
    use = Measurements(root, inputs, fields)
    out = root / "unified/qc" / ("daily-rescore-" + name)
    out.mkdir(parents=True, exist_ok=True)
    method = freeze(
        out / "method.json",
        {
            "inventory": inputs,
            "masks": fields,
            "original": signed,
            "tests": TESTS,
            "source": digest(Path(__file__)),
            "score": score.rules(),
            "forecast": expected,
        },
    )
    frames = {k: [] for k in TESTS}
    moves = {k: [] for k in TESTS}
    for ix, (t, pairs) in enumerate(sorted(plan.items()), 1):
        file = work.parent / f"{t}.npz"
        if digest(file) != ctl["files"][str(t)]:
            raise ValueError("Changed original")
        with np.load(file, allow_pickle=False) as z:
            row = trio_maps.validate(z, t, ctl["method"], pairs)
            dry = z["dry"]
        alt = trio_score.additional(work, rec, t, row)
        y, _, _ = trio_score.retrieve(root, pairs, t, radar["files"], prior, row.mask)
        for j, (s, h) in enumerate(pairs):
            if h + 2 < 36:
                continue
            sl = slice(3 * j, 3 * j + 3)
            screens = np.stack(
                [use.one(s, t + h + i, f) for i, f in enumerate(y[sl])], axis=1
            )
            values = np.stack([row.b[sl], alt[sl]], axis=1)
            for k, mask in zip(TESTS, screens, strict=True):
                a, b = evaluation.compare(
                    mask,
                    values,
                    h,
                    t,
                    s,
                    trio_score.center(s),
                    row.mask[sl.start],
                    dry[sl],
                )
                for r in a + b:
                    r["issue"] = t
                    r["start"] = t + h + 2
                frames[k].extend(a)
                moves[k].extend(b)
        if ix in (1, len(plan)) or ix % 30 == 0:
            LOG.info("Daily check %d/%d", ix, len(plan))
    use.complete()
    results = {"all": {}, "separate": {}}
    weighted = {"all": {}, "separate": {}}
    for k in TESTS:
        raw = evaluation.aggregate(frames[k], moves[k])
        for key, part in (
            ("all", raw),
            ("separate", trio_score.separate(raw, previous)),
        ):
            ok = part["base"] >= 36
            card = evaluation.scoring.group(part, ok, part["pair_base"] >= 36, 8000)
            card["weather_support"] = evaluation.summarize_strata(part, ok)
            results[key][k] = polar_rescore.extract(card)
            weighted[key][k] = balanced(part, ok)
    for key, original in (("all", report), ("separate", report["separate"])):
        polar_rescore.verify(original, results[key], None)
    return freeze(
        out / "report.json",
        {"signature": method, "late20": results, "unique20": weighted},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("inputs")
    p.add_argument("fields")
    p.add_argument("--other", nargs=2)
    LOG.info("Daily analysis %s", evaluate(**vars(p.parse_args())))
