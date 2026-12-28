"""Verify late 2025 development echoes independently against station reports.

Use the full 357-launch timing sample and the subset separated in time from
the earlier calendar. Deduplicate station hours within each sample before
counting evidence. The screen and the forecasts are read-only here.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import surface_scores as sampling
from scripts.fart_storm import archive, cases, score
from scripts.fart_unified import (
    arrays,
    daily,
    dry_diagnosis,
    region_preds,
    satellite,
    trio,
    trio_driver,
    trio_maps,
    trio_score,
    window_maps,
)
from scripts.fart_unified import surface_witness as ground

LOG = logging.getLogger(__name__)
ORIGINAL = "5d0d13da637cf7fcd1c113f84b06189752a7607534a4c1d39e66ed7cf2caa4b5"
RADAR = "2c089a50a16f8518a29a5eba915b8a34b693f193c7808c30e1206327541d701c"
ARMS = (dry_diagnosis.CONTROL, "label90")


def offer(
    best: dict,
    key: tuple,
    site: str,
    h: int,
    r: int,
    c: int,
    observed: np.ndarray,
    fields: tuple,
) -> None:
    # Antenna proximity and issuance lead decide all ties before reading intensities.
    rank = (*ground.proximity(r, c, site), h)
    if key in best and best[key][0] <= rank:
        return
    sl = (slice(r - 2, r + 3), slice(c - 2, c + 3))
    b, m, y, dry = (f[sl] for f in fields)
    flags = (
        ground.flags(b, m, y, dry)
        if y.shape == (5, 5) and np.isfinite(y).all()
        else None
    )
    best[key] = (rank, flags, observed)


def summarize(best: dict) -> dict:
    kept = [(k, item) for k, item in sorted(best.items()) if item[1] is not None]
    if not kept:
        raise ValueError("No complete 15 km station hours")
    z = np.asarray([v[2] for _, v in kept])
    f = np.asarray([v[1] for _, v in kept])
    counts = ground.table((f[:, :, None] & z[:, None]).sum(0), z.sum(0))
    blocks = sampling.records(np.asarray([k[1] for k, _ in kept]), draws=8000)

    def result(metric: str) -> dict:
        # Proxy for ground precipitation only. This is not a radar release criterion.
        actual = z[:, ground.MEASURES.index(metric) : ground.MEASURES.index(metric) + 1]
        called = f[:, :2]
        hits = called & actual
        joint = called | actual
        value = []
        resampled = []
        for k in range(2):
            a, b = sampling.interval(hits[:, k : k + 1], joint[:, k], blocks)
            value.append(float(a[0]))
            resampled.append(b[:, 0])
        return {
            "r29a": value[0],
            "candidate": value[1],
            "change": value[1] - value[0],
            "interval": sampling.bounds(resampled[1] - resampled[0]),
        }

    return {
        "counts": counts,
        "stations": len({k[0] for k, _ in kept}),
        "complete": len(kept),
        "incomplete": len(best) - len(kept),
        "weeks": blocks[1].shape[1],
        "ground_csi": {k: result(k) for k in ("weather", "gauge")},
    }


def evaluate(root: Path, other: list | None) -> str:
    name = dry_diagnosis.CONTROL
    pin = dry_diagnosis.PINS["triplets"]
    report = ORIGINAL
    if other:
        name = ARMS[1]
        pin, report = other
    maps = window_maps.folder(root, "triplets", name)
    ctl = archive.read(maps.parent / "receipt.json", region_preds.TRIPLETS)
    rec = archive.read(maps / "receipt.json", pin)
    audit = archive.read(maps / "timing" / "report.json", report)
    policy = archive.read(maps / "timing" / "method.json", audit["signature"])
    days = trio.read(root, trio_driver.PLAN)
    check = {
        "maps": pin,
        "name": name,
        "trial": "pairs-matched",
        "controls": region_preds.TRIPLETS,
        "radar": RADAR,
        "known": arrays.OUTCOMES["development"],
        "code": digest(Path(trio_score.__file__)),
        "plan": trio_driver.PLAN,
        "gap": daily.GAP,
        "distant": satellite.PLANS["fit"],
    }
    if any(policy.get(k) != v for k, v in check.items()) or any(
        set(r["files"]) != set(map(str, days)) for r in (ctl, rec, audit)
    ):
        raise ValueError("Wrong daily comparisons")
    obs = archive.read(root / "unified/triplets/radar/receipt.json", RADAR)
    prior = arrays.receipt(
        root, "development", "outcomes", arrays.OUTCOMES["development"]
    )
    previous = np.asarray(
        cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
    )
    data = ground.Ground("fit")
    groups = {"all": {}, "separate": {}}
    totals = {k: np.zeros(6, "i8") for k in groups}
    ids = {}
    for idx, (t, pairs) in enumerate(sorted(days.items()), 1):
        path = maps.parent / f"{t}.npz"
        if digest(path) != ctl["files"][str(t)]:
            raise ValueError("Changed matched inputs")
        with np.load(path, allow_pickle=False) as z:
            row = trio_maps.validate(z, t, ctl["method"], pairs)
            dry = z["dry"]
        m = trio_score.additional(maps, rec, t, row)
        y, scans, _ = trio_score.retrieve(root, pairs, t, obs["files"], prior, row.mask)
        for k, v in scans.items():
            if ids.setdefault(k, v) != v:
                raise ValueError("A repeated verifying volume changed")
        for j, (s, lead) in enumerate(pairs):
            clocks = t + lead + np.arange(3)
            separate = daily.distant(clocks, previous).all()
            chosen = ["all", "separate"] if separate else ["all"]
            for offset, clock in enumerate(clocks):
                i = j * 3 + offset
                h = lead + offset
                if h < 36:
                    continue
                ok = np.isfinite(y[i])
                if not ok.any():
                    continue
                wet = (y[i] >= 20) & ok
                a = (row.b[i] >= 20) & ok
                b = (m[i] >= 20) & ok
                counts = np.array(
                    [
                        ok.sum(),
                        wet.sum(),
                        a.sum(),
                        b.sum(),
                        (a & wet).sum(),
                        (b & wet).sum(),
                    ]
                )
                for k in chosen:
                    totals[k] += counts
                found = data.reports(int(clock), trio_score.center(s))
                for station, u, v, flags in zip(*found, strict=True):
                    if ok[u, v]:
                        for k in chosen:
                            offer(
                                groups[k],
                                (int(station), int(clock)),
                                s,
                                h,
                                int(u),
                                int(v),
                                flags,
                                (row.b[i], m[i], y[i], dry[i]),
                            )
        if idx in (1, len(days)) or idx % 50 == 0:
            LOG.info("Checked %d/%d timing days", idx, len(days))
    if set(ids) != set(obs["files"]):
        raise ValueError("Missing timing hours")
    for k, counts in totals.items():
        before = audit if k == "all" else audit["separate"]
        q = before["late"]["thresholds"]["20"]["counts"]
        if not np.array_equal(
            counts,
            [q["measured"][0], q["observed_echo"][0], *q["predicted_echo"], *q["hit"]],
        ):
            raise ValueError("Different radar exposure or forecast")
    result = {
        "name": name,
        "code": digest(Path(__file__)),
        "matching": digest(Path(ground.__file__)),
        "stations": digest(data.file),
        "signed": report,
        "inputs": check,
        "groups": {k: summarize(v) for k, v in groups.items()},
    }
    return freeze(root / "unified/qc" / f"station-daily-{name}.json", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--other", nargs=2)
    a = p.parse_args()
    LOG.info("Station check %s", evaluate(a.root, a.other))
