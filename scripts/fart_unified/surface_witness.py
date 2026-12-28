"""Independent ASOS check on the two signed late development forecasts.

These station reports postdate launch. This reader is for verification only.
The last report in (H-1,H] and then (H,H+1] bracket the valid hour H. Keep
missing observations missing. An echo aloft need not reach the ground.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import archive, domain, observations, records
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import arrays, dry_diagnosis, scene_audit

LOG = logging.getLogger(__name__)
YEARS = {"extra": 2024, "fit": 2025}
WIDTHS = (1, 5, 11)
FEATURES = (
    "base",
    "candidate",
    "new",
    "lost",
    "shared",
    "new_dry",
    "radar",
    "new_hit",
    "new_dry_hit",
    "base_hit",
    "candidate_hit",
    "only_radar",
)
MEASURES = (
    "count",
    "weather",
    "gauge",
    "cloud",
    "clear",
    "wet_previous",
    "wet_following",
)


class Ground:
    def __init__(self, g: str):
        if g not in YEARS:
            raise ValueError("Development only")
        year = YEARS[g]
        self.file = observations.PROCESSED / f"surface-{year}.npy"
        self.sites = archive.catalog()["surface"]
        self.start = observations.hour(datetime.fromisoformat(f"{year}-01-01T00:00Z"))
        end = observations.hour(datetime.fromisoformat(f"{year + 1}-01-01T00:00Z"))
        self.data = np.load(self.file, mmap_mode="r")[: end - self.start]
        if self.data.shape != (
            end - self.start,
            len(self.sites),
            len(observations.SURFACE),
        ):
            raise ValueError("Missing station hours")
        points = []
        for i, s in enumerate(self.sites):
            if s["asos"] and s["gauge"]:
                z = domain.pixel(s["lat"], s["lon"])
                if z is not None:
                    points.append((i, *z))
        self.index = np.array(points, dtype=int)
        self.usable = records.gauge_targets(self.data, self.start)

    def reports(self, t: int, center: tuple) -> tuple:
        when = t - self.start
        if not 0 <= when < len(self.data) - 1:
            raise ValueError("Unavailable verification year")
        idx, r, c = self.index.T
        u = r - center[0] + 64
        v = c - center[1] + 64
        sel = (u >= 0) & (v >= 0) & (u < 128) & (v < 128)
        ids = idx[sel]
        x = self.data[when : when + 2, ids, :]
        good, obs = reported(x, self.usable[when : when + 2, ids])
        return ids[good], u[sel][good], v[sel][good], obs[good]


def reported(x: np.ndarray, usable: np.ndarray) -> tuple:
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or x.shape[-1] != len(observations.SURFACE)
        or x.shape[:2] != usable.shape
    ):
        raise ValueError("Two station hours required")
    rain = x[..., observations.SURFACE.index("inch")]
    present = x[..., observations.SURFACE.index("wet")]
    sky = x[..., observations.SURFACE.index("sky")]
    keep = (usable & np.isfinite(present) & np.isfinite(rain)).all(axis=0)
    obs = np.column_stack(
        (
            np.ones(len(keep), bool),
            (present > 0).any(0),
            (rain >= 0.01).any(0),
            np.isfinite(sky).all(0),
            (sky == 0).all(0),
            present[0] > 0,
            present[1] > 0,
        )
    )
    return keep, obs


def flags(b: np.ndarray, m: np.ndarray, y: np.ndarray, dry: np.ndarray) -> np.ndarray:
    if not (b.shape == m.shape == y.shape == dry.shape) or not np.isfinite(y).all():
        raise ValueError("Incomplete radar window")
    a = b >= 20
    c = m >= 20
    radar = y >= 20
    new = c.any() and not a.any()
    origin = new and bool(np.all(dry[c]))
    hit = bool(np.any(c & radar))
    return np.asarray(
        [
            a.any(),
            c.any(),
            new,
            a.any() and not c.any(),
            a.any() and c.any(),
            origin,
            radar.any(),
            new and hit,
            origin and hit,
            (a & radar).any(),
            hit,
            radar.any() and not (a.any() or c.any()),
        ]
    )


def table(counts: np.ndarray, exposures: np.ndarray) -> dict:
    if not np.array_equal(counts[1] - counts[0], counts[2] - counts[3]) or np.any(
        counts > exposures
    ):
        raise ValueError("Unmatched ASOS exposures")
    return {
        name: {k: int(q) for k, q in zip(MEASURES, row, strict=True)}
        for name, row in zip(("all", *FEATURES), [exposures, *counts], strict=True)
    }


def proximity(r: int, c: int, site: str) -> tuple[int, str]:
    """Rank overlapping station clocks only by distance to antenna pixel and site."""
    return (int((r - 64) ** 2 + (c - 64) ** 2), str(site))


def run(root: Path, g: str) -> str:
    ground = Ground(g)
    data = scene_audit.Calendar(root, g)
    centers = data.reader.ref.info["centers"]
    witnesses = set()
    totals = np.zeros((len(WIDTHS), len(FEATURES), len(MEASURES)), "i8")
    active = np.zeros((len(WIDTHS), len(MEASURES)), "i8")
    issues = {}
    repeats = 0
    for t in data.reader.issues:
        numbers = np.zeros_like(totals)
        exposures = np.zeros_like(active)
        row, dry, y, ids, _ = data.data(t)
        closest = {}
        for i in ids:
            h = int(row.h[i])
            if h < 36:
                continue
            s = row.s[i]
            stations, u, v, obs = ground.reports(t + h, centers[s])
            for sid, r, c, z in zip(stations, u, v, obs, strict=True):
                if not np.isfinite(y[i, r, c]):
                    continue
                key = (int(sid), t + h)
                order = proximity(r, c, s)
                if key in closest:
                    repeats += 1
                    if closest[key][0] <= order:
                        continue
                closest[key] = order, i, r, c, z
        for key, (_distance, i, r, c, z) in closest.items():
            if key in witnesses:
                raise ValueError("Station hour belongs to multiple launches")
            witnesses.add(key)
            for k, w in enumerate(WIDTHS):
                d = w // 2
                rr = slice(r - d, r + d + 1)
                cc = slice(c - d, c + d + 1)
                ind = (i, rr, cc)
                yy = y[ind]
                if yy.shape != (w, w) or not np.isfinite(yy).all():
                    continue
                yes = flags(row.b[ind], row.m[ind], yy, dry[ind])
                numbers[k] += yes[:, None] & z[None]
                exposures[k] += z
        active += exposures
        totals += numbers
        issues[str(t)] = {
            str(w): table(numbers[k], exposures[k]) for k, w in enumerate(WIDTHS)
        }
        LOG.info(
            "ASOS %s %d/%d, %d station hours",
            g,
            len(issues),
            len(data.reader.issues),
            len(witnesses),
        )
    if not witnesses or len(witnesses) != active[0, 0]:
        raise ValueError("Incorrect station accounting")
    result = {
        "group": g,
        "control": scene_audit.compare.CONTROLS[g],
        "candidate": dry_diagnosis.PINS[g],
        "radar": arrays.OUTCOMES[g],
        "data": digest(ground.file),
        "code": digest(Path(__file__)),
        "monthly": records.GAUGE_QC,
        "overlaps": repeats,
        "starts": len(issues),
        "stations": len({w[0] for w in witnesses}),
        "overall": {str(w): table(totals[k], active[k]) for k, w in enumerate(WIDTHS)},
        "by_launch": issues,
    }
    dest = root / "unified/qc"
    dest.mkdir(exist_ok=True, parents=True)
    return freeze(dest / f"ground-v2-{g}.json", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("g", choices=YEARS)
    x = p.parse_args()
    LOG.info("Station check %s", run(x.root, x.g))
